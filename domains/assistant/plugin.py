"""基础助手业务插件：声明专属 agent_id、配置文件与提示词目录。"""

from agent_runtime.contracts.plugins import AgentPlugin

plugin = AgentPlugin(
    name="assistant-domain",
    agent_id="assistant",
    config_path="config/agents/assistant.json",
    prompt_dir="config/prompts/assistant",
)
