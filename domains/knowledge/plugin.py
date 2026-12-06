"""知识问答业务插件：声明专属 agent_id、配置文件与提示词目录。"""

from agent_runtime.contracts.plugins import AgentPlugin

plugin = AgentPlugin(
    name="knowledge-domain",
    agent_id="knowledge",
    config_path="config/agents/knowledge.json",
    prompt_dir="config/prompts/knowledge",
)
