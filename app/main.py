import os, time
from dotenv import load_dotenv
from typing import Optional
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from azure.ai.agents import AgentsClient
from azure.ai.agents.models import DeepResearchTool, MessageRole, ThreadMessage

# .envファイルから環境変数を読み込む
load_dotenv()

def fetch_and_print_new_agent_response(
    thread_id: str,
    agents_client: AgentsClient,
    last_message_id: Optional[str] = None,
) -> Optional[str]:
    """
    エージェントからの新しい応答を取得して表示する
    
    Args:
        thread_id: スレッドID
        agents_client: エージェントクライアント
        last_message_id: 前回取得したメッセージID
        
    Returns:
        取得したメッセージのID（新しいメッセージがない場合は前回のID）
    """
    response = agents_client.messages.get_last_message_by_role(
        thread_id=thread_id,
        role=MessageRole.AGENT,
    )
    # 新しいメッセージがない場合は処理をスキップ
    if not response or response.id == last_message_id:
        return last_message_id

    # エージェントの応答を表示
    print("\nAgent response:")
    print("\n".join(t.text.value for t in response.text_messages))

    # URL引用を表示
    for ann in response.url_citation_annotations:
        print(f"URL Citation: [{ann.url_citation.title}]({ann.url_citation.url})")

    return response.id


def create_research_summary(
        message: ThreadMessage,
        filepath: str = "research_summary.md"
) -> None:
    """
    研究サマリーをMarkdownファイルとして保存する
    
    Args:
        message: エージェントからのメッセージ
        filepath: 保存先ファイルパス
    """
    if not message:
        print("No message content provided, cannot create research summary.")
        return

    with open(filepath, "w", encoding="utf-8") as fp:
        # テキストサマリーを書き込む
        text_summary = "\n\n".join([t.text.value.strip() for t in message.text_messages])
        fp.write(text_summary)

        # URL引用がある場合は参考文献セクションを追加
        if message.url_citation_annotations:
            fp.write("\n\n## References\n")
            seen_urls = set()
            for ann in message.url_citation_annotations:
                url = ann.url_citation.url
                title = ann.url_citation.title or url
                # 重複したURLは除外
                if url not in seen_urls:
                    fp.write(f"- [{title}]({url})\n")
                    seen_urls.add(url)

    print(f"Research summary written to '{filepath}'.")


# Azure AI Projectクライアントを初期化
project_client = AIProjectClient(
    endpoint=os.getenv("PROJECT_ENDPOINT"),
    credential=DefaultAzureCredential(),
)

# Bing接続IDを取得
conn_id = project_client.connections.get(name=os.getenv("BING_RESOURCE_NAME")).id


# Deep Researchツールを初期化（Bing接続IDとDeep Researchモデルデプロイメント名を使用）
deep_research_tool = DeepResearchTool(
    bing_grounding_connection_id=conn_id,
    deep_research_model=os.getenv("DEEP_RESEARCH_MODEL_DEPLOYMENT_NAME"),
)

# Deep Researchツールを持つエージェントを作成し、実行を処理
with project_client:

    with project_client.agents as agents_client:

        # Deep Researchツールを持つ新しいエージェントを作成
        # 注意: 既存のエージェントにDeep Researchを追加する場合は、
        # get_agent(agent_id)で取得してからツールを更新してください
        agent = agents_client.create_agent(
            model=os.getenv("MODEL_DEPLOYMENT_NAME"),
            name="my-agent",
            instructions="You are a helpful Agent that assists in researching scientific topics.",
            tools=deep_research_tool.definitions,
        )

        print(f"Created agent, ID: {agent.id}")

        # 通信用のスレッドを作成
        thread = agents_client.threads.create()
        print(f"Created thread, ID: {thread.id}")

        # スレッドにメッセージを作成
        message = agents_client.messages.create(
            thread_id=thread.id,
            role="user",
            content=(
                "Give me the latest research into quantum computing over the last year."
            ),
        )
        print(f"Created message, ID: {message.id}")

        print(f"Start processing the message... this may take a few minutes to finish. Be patient!")
        
        # エージェントの実行を開始
        run = agents_client.runs.create(thread_id=thread.id, agent_id=agent.id)
        last_message_id = None
        
        # 実行ステータスがqueued または in_progressの間はポーリングを続ける
        while run.status in ("queued", "in_progress"):
            time.sleep(1)
            run = agents_client.runs.get(thread_id=thread.id, run_id=run.id)

            # 新しい応答があれば取得して表示
            last_message_id = fetch_and_print_new_agent_response(
                thread_id=thread.id,
                agents_client=agents_client,
                last_message_id=last_message_id,
            )
            print(f"Run status: {run.status}")

        print(f"Run finished with status: {run.status}, ID: {run.id}")

        # 実行が失敗した場合はエラーを表示
        if run.status == "failed":
            print(f"Run failed: {run.last_error}")

        # スレッドからエージェントの最終メッセージを取得して研究サマリーを作成
        final_message = agents_client.messages.get_last_message_by_role(
            thread_id=thread.id, role=MessageRole.AGENT
        )
        if final_message:
            create_research_summary(final_message)

        # 実行が完了したらエージェントを削除してクリーンアップ
        # 注意: エージェントを後で再利用する場合はこの行をコメントアウトしてください
        agents_client.delete_agent(agent.id)
        print("Deleted agent")