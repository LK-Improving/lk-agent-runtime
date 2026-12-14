.PHONY: help sync sync-dev sync-ext migrate migrate-check cli cli-mock serve test lint \
	verify-core-isolation prune-ext prune-mcp prune-files prune-skills prune-memory prune-rag prune-all-extensions \
	docker-build docker-up docker-up-rag docker-up-infra docker-down

UV ?= uv
EXT ?=
EXTRAS ?=
IMAGE_TAG ?= latest

help:
	@echo "lk-agent-runtime 常用开发与一键裁剪命令："
	@echo "  make sync                    安装核心依赖"
	@echo "  make sync-dev                安装核心 + 开发测试依赖"
	@echo "  make sync-ext EXT=mcp        安装指定扩展可选依赖 (mcp/files/memory/rag)"
	@echo "  make migrate                 执行 Alembic 数据库迁移 (upgrade head)"
	@echo "  make cli / make cli-mock     启动本地调试终端（实时 / 零 Key Mock 模式）"
	@echo "  make serve                   启动 FastAPI SSE 服务 (http://127.0.0.1:8000)"
	@echo "  make test / make lint        运行 pytest 单元测试 / ruff 代码检查"
	@echo "  make verify-core-isolation   验证 core/ 零反向依赖（不导入 extensions/domain）"
	@echo ""
	@echo "一键裁剪扩展命令（删除插件目录 + 清理 .env ENABLED_EXTENSIONS + 验证 core 零报错）："
	@echo "  make prune-ext EXT=<name>    裁剪指定插件 (mcp | files | skills | memory | rag)"
	@echo "  make prune-mcp               一键裁剪 extensions/mcp"
	@echo "  make prune-files             一键裁剪 extensions/files"
	@echo "  make prune-skills            一键裁剪 extensions/skills"
	@echo "  make prune-memory            一键裁剪 extensions/memory"
	@echo "  make prune-rag               一键裁剪 extensions/rag"
	@echo "  make prune-all-extensions    一键裁剪全部 5 个可选扩展目录，保留极简内核"
	@echo ""
	@echo "容器化部署命令（支持按 EXTRAS 按需打包扩展）："
	@echo "  make docker-build [EXTRAS=mcp,rag]  多阶段构建轻量镜像（默认最小内核）"
	@echo "  make docker-up                      默认轻量拉起（先 migrate 再启 app）"
	@echo "  make docker-up-rag                  拉起应用 + Qdrant（--profile rag）"
	@echo "  make docker-up-infra                拉起应用 + Qdrant + Postgres + Redis（--profile infra）"
	@echo "  make docker-down                    停止并清理全部 Compose 服务"

sync:
	$(UV) sync

sync-dev:
	$(UV) sync --extra dev

sync-ext:
	@test -n "$(EXT)" || (echo "请指定扩展名，例如: make sync-ext EXT=mcp" && exit 1)
	$(UV) sync --extra $(EXT)

migrate:
	$(UV) run alembic upgrade head

migrate-check:
	$(UV) run alembic check

cli:
	$(UV) run python cli.py

cli-mock:
	$(UV) run python cli.py --mock

serve:
	$(UV) run uvicorn server.app:app --host 127.0.0.1 --port 8000 --reload

test:
	$(UV) run pytest -v

lint:
	$(UV) run ruff check .

verify-core-isolation:
	$(UV) run python -c "import sys, core; bad = [m for m in sys.modules if m == 'extensions' or m.startswith('extensions.') or m == 'domain' or m.startswith('domain.')]; assert not bad, f'Core isolation violated: {bad}'; print('OK: core/ 零反向依赖验证通过')"

prune-ext:
	$(UV) run python -c "import re, shutil; from pathlib import Path; ext = '$(EXT)'.strip().lower(); assert ext and re.match(r'^[a-z][a-z0-9_]*$$', ext) and ext != 'loader', f'无效扩展名: {ext!r}（用法: make prune-ext EXT=rag）'; target = Path('extensions') / ext; test_file = Path('tests') / f'test_ext_{ext}.py'; api_file = Path('server') / 'api' / f'{ext}.py'; (shutil.rmtree(target), print(f'已删除目录: {target}')) if target.exists() else print(f'目录不存在，跳过: {target}'); (test_file.unlink(), print(f'已删除单测: {test_file}')) if test_file.exists() else None; (api_file.unlink(), print(f'已删除路由: {api_file}')) if api_file.exists() else None; env_path = Path('.env'); lines = env_path.read_text(encoding='utf-8').splitlines() if env_path.exists() else []; new_lines = [('ENABLED_EXTENSIONS=' + ','.join([x.strip() for x in line.split('=', 1)[1].split(',') if x.strip() and x.strip().lower() != ext])) if line.startswith('ENABLED_EXTENSIONS=') else line for line in lines]; env_path.write_text('\n'.join(new_lines) + '\n', encoding='utf-8') if env_path.exists() else None; print(f'扩展 {ext} 裁剪完成。')"
	@$(MAKE) verify-core-isolation

prune-mcp:
	@$(MAKE) prune-ext EXT=mcp

prune-files:
	@$(MAKE) prune-ext EXT=files

prune-skills:
	@$(MAKE) prune-ext EXT=skills

prune-memory:
	@$(MAKE) prune-ext EXT=memory

prune-rag:
	@$(MAKE) prune-ext EXT=rag

prune-all-extensions:
	$(UV) run python -c "import shutil; from pathlib import Path; exts = ('mcp', 'files', 'skills', 'memory', 'rag'); [shutil.rmtree(Path('extensions') / e) for e in exts if (Path('extensions') / e).exists()]; [Path('tests', f'test_ext_{e}.py').unlink() for e in exts if Path('tests', f'test_ext_{e}.py').exists()]; [Path('server', 'api', f'{e}.py').unlink() for e in exts if Path('server', 'api', f'{e}.py').exists()]; env_path = Path('.env'); lines = env_path.read_text(encoding='utf-8').splitlines() if env_path.exists() else []; new_lines = ['ENABLED_EXTENSIONS=' if line.startswith('ENABLED_EXTENSIONS=') else line for line in lines]; env_path.write_text('\n'.join(new_lines) + '\n', encoding='utf-8') if env_path.exists() else None; print('全部可选扩展目录已裁剪完成。')"
	@$(MAKE) verify-core-isolation

docker-build:
	docker build --build-arg EXTRAS="$(EXTRAS)" -t lk-agent-runtime:$(IMAGE_TAG) .

docker-up:
	docker compose up -d --build

docker-up-rag:
	docker compose --profile rag up -d --build

docker-up-infra:
	docker compose --profile infra up -d --build

docker-down:
	docker compose --profile rag --profile infra down
