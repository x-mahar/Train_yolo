import ollama
import json
import re


def extract_actions(prompt: str, model: str = 'llama3') -> dict:
    """
    Converts user natural language prompt into structured JSON of image editing actions
    using the LLaMA 3 model through Ollama.
    """

    system_instruction = (
        "You are an assistant that extracts structured image editing instructions "
        "in JSON format from natural language prompts.\n\n"
        "Only return the JSON — no markdown or text. Output must look like:\n"
        "{\n"
        "  \"actions\": [\n"
        "    { \"type\": \"add_box\", \"label\": \"Firewall\", \"position\": \"above\", \"reference\": \"Database\" },\n"
        "    { \"type\": \"enhance_quality\" }\n"
        "  ]\n"
        "}\n\n"
        "Allowed action types:\n"
        "- add_box: label, position (above/below/left/right), reference (optional)\n"
        "- add_arrow: from, to\n"
        "- add_text: content, position, reference (optional)\n"
        "- enhance_quality\n"
        "Return only valid JSON."
    )

    # Build messages for chat-style LLMs
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": prompt}
    ]

    try:
        response = ollama.chat(model=model, messages=messages)
        content = response['message']['content']

        # Extract JSON from response safely
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if not match:
            raise ValueError("No valid JSON found in response.")

        return json.loads(match.group(0))

    except Exception as e:
        raise RuntimeError(f"Intent extraction failed: {str(e)}")
