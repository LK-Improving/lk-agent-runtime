"""在工作区根目录运行 python -m apps.api；默认仅监听本机。"""

import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "agent_runtime.bootstrap.server:application",
        factory=True,
        loop="agent_runtime.bootstrap.event_loop:postgres_loop",
        host=os.getenv("AGENT_RUNTIME_API_HOST", "127.0.0.1"),
        port=18080,
        access_log=False,
        log_level="critical",
    )
