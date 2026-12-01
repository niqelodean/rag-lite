import json
from retrieve import Retriever

# Initialize the retriever
r = Retriever()

# Load your questions
with open("eval/questions.json", "r") as f:
    questions = json.load(f)

# The IDs Claude told you to check
target_ids = ["q007", "q015", "q020", "q021", "q042"]

for q in questions:
    if q["id"] not in target_ids:
        continue
    
    # Skip refuse questions for this check
    if q.get("should_refuse"):
        continue

    print(f"\n{'='*60}")
    print(f"ID: {q['id']}")
    print(f"Question: {q['question']}")
    print(f"Expected Sources: {q['expected_sources']}")
    print(f"{'-'*60}")
    print("What the system ACTUALLY retrieved:")
    
    results = r.search(q["question"], k=3)
    for i, hit in enumerate(results):
        print(f"  {i+1}. {hit['source']} (score: {hit['score']:.3f})")