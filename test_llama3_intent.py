import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from refine_engine.extract_intent import extract_actions
import json

prompt = "Add a box labeled 'Firewall' above the Database, and draw an arrow from the Database to the Firewall. Also enhance the image quality."

actions = extract_actions(prompt, model='llama3')

print(json.dumps(actions, indent=2))
