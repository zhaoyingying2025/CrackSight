# -*- coding: utf-8 -*-
"""项目启动入口：等价于 `python web/app.py`，但自动把项目根目录加入 sys.path。

直接运行 `python web/app.py` 时 sys.path 只包含 web/ 目录，`import src...` 会失败
（需要额外设置 PYTHONPATH）；用本脚本启动则不需要任何环境变量：

    python run_server.py                       # 0.0.0.0:5001
    python run_server.py --port 5002 --host 127.0.0.1
    python run_server.py --cpu                 # 强制 CPU、不加载本地大模型
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--cpu", action="store_true", help="强制 CPU、跳过本地大模型加载")
    args = parser.parse_args()

    if args.cpu:
        os.environ["CRACKSIGHT_FORCE_CPU"] = "1"

    from web.app import app

    print(f"服务启动：http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}/")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
