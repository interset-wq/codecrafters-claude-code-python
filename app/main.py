import argparse
import os
import sys
import json

# from dotenv import load_dotenv


from openai import OpenAI

# load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        # max_tokens=2000,
        messages=[{"role": "user", "content": args.p}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read and return the contents of a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "The path to the file to read",
                            }
                        },
                        "required": ["file_path"],
                    },
                },
            }
        ],
    )

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    msg = chat.choices[0].message
    # =====核心修改=====
    # 有工具调用 → 读文件打印内容
    if msg.tool_calls:
        for tc in msg.tool_calls:
            tool_args = json.loads(tc.function.arguments)
            if tc.function.name == "Read":
                with open(tool_args["file_path"]) as f:
                    print(f.read())
    # 无工具调用 → 直接打印AI返回文本（比如数字1）
    else:
        print(msg.content.strip())

if __name__ == "__main__":
    main()
