import os
import time
from typing import Optional

from dotenv import load_dotenv
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from azure.ai.agents import AgentsClient
from azure.ai.agents.models import DeepResearchTool, MessageRole, ThreadMessage

# .envファイルから環境変数を読み込む
load_dotenv()

def require_env(key: str) -> str:
    """必須環境変数を取得し未設定なら明示的に例外を送出する。

    Args:
        key: 取得する環境変数名
    Returns:
        取得した値（空文字列やNoneは許可しない）
    Raises:
        EnvironmentError: 環境変数が未設定の場合
    """
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"環境変数 '{key}' が設定されていません。 .env を確認してください。"
        )
    return value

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
    print("\nエージェントの応答:")
    print("\n".join(t.text.value for t in response.text_messages))

    # URL引用を表示
    for ann in response.url_citation_annotations:
        print(f"URL引用: [{ann.url_citation.title}]({ann.url_citation.url})")

    return response.id


def create_research_summary(
    message: ThreadMessage,
    filepath: str = "research_summary.md",
) -> None:
    """
    研究サマリーをMarkdownファイルとして保存する
    
    Args:
        message: エージェントからのメッセージ
        filepath: 保存先ファイルパス
    """
    if not message:
        print("メッセージの内容が提供されていないため、研究サマリーを作成できません。")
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

    print(f"研究サマリーを '{filepath}' に保存しました。")


def main() -> None:
    """Deep Researchデモのエントリーポイント。"""

    # 必須環境変数取得（None回避）
    project_endpoint = require_env("PROJECT_ENDPOINT")
    bing_resource_name = require_env("BING_RESOURCE_NAME")
    deep_research_model_deployment = require_env("DEEP_RESEARCH_MODEL_DEPLOYMENT_NAME")
    model_deployment_name = require_env("MODEL_DEPLOYMENT_NAME")

    # Azure AI Projectクライアント初期化
    project_client = AIProjectClient(
        endpoint=project_endpoint,
        credential=DefaultAzureCredential(),
    )

    # Bing接続ID取得
    conn_id = project_client.connections.get(name=bing_resource_name).id

    # Deep Researchツール初期化
    deep_research_tool = DeepResearchTool(
        bing_grounding_connection_id=conn_id,
        deep_research_model=deep_research_model_deployment,
    )

    with project_client:
        with project_client.agents as agents_client:
            agent = agents_client.create_agent(
                model=model_deployment_name,
                name="my-agent",
                instructions="あなたは、Microsoft Azure の調査・研究を支援する優秀なエージェントです。",
                tools=deep_research_tool.definitions,
            )
            print(f"エージェントを作成しました。ID: {agent.id}")

            thread = agents_client.threads.create()
            print(f"スレッドを作成しました。ID: {thread.id}")

            message = agents_client.messages.create(
                thread_id=thread.id,
                role="user",
                content="""
                マイクロソフトの2025年の最新動向について調査してください。
                1. **技術革新や製品発表**（例：AI、クラウド、Windowsなど）  
                2. **ビジネス戦略**（例：政府との提携、買収、パートナーシップなど）  
                3. **財務状況**（例：収益、株価、利益率など）  
                4. **社会的責任や環境施策**（例：持続可能性プロジェクトなど）  
                5. **その他特定分野のトピック**（例：ゲーム事業、Azure、GitHub、LinkedInなど)
                """,
            )
            print(f"メッセージを作成しました。ID: {message.id}")
            print("メッセージの処理を開始します... 完了までに数分かかる場合があります。しばらくお待ちください。")

            run = agents_client.runs.create(thread_id=thread.id, agent_id=agent.id)
            last_message_id: Optional[str] = None

            while run.status in ("queued", "in_progress"):
                time.sleep(1)
                run = agents_client.runs.get(thread_id=thread.id, run_id=run.id)
                last_message_id = fetch_and_print_new_agent_response(
                    thread_id=thread.id,
                    agents_client=agents_client,
                    last_message_id=last_message_id,
                )
                print(f"実行ステータス: {run.status}")

            print(f"実行が完了しました。ステータス: {run.status}, ID: {run.id}")
            if run.status == "failed":
                print(f"実行が失敗しました: {run.last_error}")

            final_message = agents_client.messages.get_last_message_by_role(
                thread_id=thread.id,
                role=MessageRole.AGENT,
            )
            if final_message:
                create_research_summary(final_message)

            agents_client.delete_agent(agent.id)
            print("エージェントを削除しました")


if __name__ == "__main__":
    main()