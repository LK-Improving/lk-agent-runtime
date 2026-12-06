"""基础助手业务插件：声明专属 agent_id、配置文件、提示词目录与只读工具。"""

from agent_runtime.contracts.plugins import AgentPlugin

from domains.assistant.tools import registered_lookup_faq

plugin = AgentPlugin(
    name="assistant-domain",
    agent_id="assistant",
    config_path="config/agents/assistant.json",
    prompt_dir="config/prompts/assistant",
    read_tools=(registered_lookup_faq(),),
)
