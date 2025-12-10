import sys
import argparse
from src.api import app
import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Multilingual RAG System")
    parser.add_argument("--mode", choices=["api", "process"], default="api",
                       help="Run mode: 'api' for API server, 'process' for dataset processing")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="API host")
    parser.add_argument("--port", type=int, default=8000, help="API port")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    
    args = parser.parse_args()
    
    if args.mode == "api":
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            reload=args.reload
        )
    elif args.mode == "process":
        print("Use scripts/process_dataset.py to process datasets")
        sys.exit(1)


if __name__ == "__main__":
    main()
