import os
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "openai/gpt-oss-120b"   

tools = [{
    "type": "function",
    "function": {
        "name": "get_flagged_count",
        "description": "Number of claims flagged for review",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}]

resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "How many claims were flagged?"}],
    tools=tools,
    tool_choice="auto",
)
print(resp.choices[0].message.tool_calls)