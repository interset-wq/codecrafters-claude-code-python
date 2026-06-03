import argparse
import os
import sys
import json
import subprocess

from dotenv import load_dotenv


from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = [{"role": "user", "content": args.p}]

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            max_tokens=2000,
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
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Write",
                        "description": "Write content to a file",
                        "parameters": {
                            "type": "object",
                            "required": ["file_path", "content"],
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path of the file to write to",
                                },
                                "content": {
                                    "type": "string",
                                    "description": "The content to write to the file",
                                },
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "description": "Execute a shell command",
                        "parameters": {
                            "type": "object",
                            "required": ["command"],
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "The command to execute",
                                }
                            },
                        },
                    },
                },
            ],
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        # You can use print statements as follows for debugging, they'll be visible when running tests.
        print("Logs from your program will appear here!", file=sys.stderr)

        msg = chat.choices[0].message
        messages.append(msg)

        if msg.tool_calls:
            for tc in msg.tool_calls:
                tool_args = json.loads(tc.function.arguments)
                if tc.function.name == "Read":
                    with open(tool_args["file_path"]) as f:
                        # print(f.read())
                        tc_res = f.read()
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.id, "content": tc_res}
                        )
                elif tc.function.name == "Write":
                    tc_res = tool_args["content"]
                    with open(tool_args["file_path"], "w+", encoding="utf-8") as f:
                        f.write(tc_res)
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.id, "content": tc_res}
                        )
                elif tc.function.name == "Bash":
                    cmd = tool_args["command"]
                    tc_res = subprocess.run(
                        cmd,
                        shell=True,
                        capture_output=True,
                        text=True
                    )
                    output = tc_res.stdout + tc_res.stderr
                    print(output)
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": output}
                    )

        else:
            print(msg.content.strip())
            break


if __name__ == "__main__":
    main()
