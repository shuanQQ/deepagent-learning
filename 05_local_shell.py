"""本地 Shell 示例：生成 Python 包，自动运行 pytest。"""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from deepagents.backends.protocol import ExecuteResponse
from langsmith import tracing_context


class PytestBackend(LocalShellBackend):
    """同步和异步调用都只接受本示例的测试命令。"""

    def _execute(self, command, **kwargs):
        if command.strip() != "python -m pytest -q":
            return ExecuteResponse(output="仅允许 python -m pytest -q", exit_code=1)
        return super()._execute(f'"{sys.executable}" -m pytest -q', **kwargs)


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    # 临时目录在退出时自动删除。LocalShellBackend 不隔离本机。
    with TemporaryDirectory() as workspace, tracing_context(enabled=False):
        env = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP") if k in os.environ}
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.defpath
        backend = PytestBackend(root_dir=workspace, virtual_mode=True, env=env, timeout=30)
        agent = create_deep_agent(
            model="deepseek:deepseek-flash",
            system_prompt="你是 Python 编程助手。只使用文件工具写代码，不委派任务。",
            backend=backend,
        )

        prompt = (
            "用 write_file 创建 /calc/__init__.py，定义 add(a, b)，"
            "再创建 /test_calc.py，用两个测试覆盖正数和负数加法。"
            "Shell 已在项目根目录，严禁 cd，只执行一次 python -m pytest -q，不安装依赖。用中文报告结果。"
        )
        result = agent.invoke({"messages": [("user", prompt)]})

        for message in result["messages"]:
            if isinstance(message, ToolMessage) and message.name == "execute":
                print("Shell 输出：", message.content)
        print(result["messages"][-1].content)


if __name__ == "__main__":
    main()

