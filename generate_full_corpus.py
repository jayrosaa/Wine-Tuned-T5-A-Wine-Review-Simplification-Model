import pandas as pd
import ollama
import os
import time
import re

# load the full dataset
input_file = "reviews_dataset.csv"
output_file = "translated_dataset_full.csv"

raw_df = pd.read_csv(input_file).dropna(subset=["input_text"])
total_rows = len(raw_df)

# if the file is already created, continue run where we left off
if os.path.exists(output_file):
    processed_df = pd.read_csv(output_file)
    processed_ids = set(processed_df['id'].values)
    print(f"Resuming run... {len(processed_ids)} rows already saved.")
# otherwise, create the file
else:
    processed_ids = set()
    pd.DataFrame(columns=["id", "input_text", "target_text"]).to_csv(output_file, index=False)

# define the system prompt with constraints and examples
SYSTEM_PROMPT = """<task_context>
You are a plain-English translator. Your job is to translate expert, jargon-heavy wine reviews into ultra-accessible explanations for absolute beginners.
</task_context>

<strict_rules>
1. ABSOLUTE JARGON BAN: You are STRICTLY FORBIDDEN from using these words: 
   "tannin", "tannins", "palate", "nose", "structure", "structured", "gripping", "cellar", "cellaring", "acidity", "finish", "finishes", "notes", "cassis", "terroir", "astringent", "complex", "complexity", "nuance", "nuances".
2. STRICT LENGTH CAP: Target text MUST be shorter than or equal to input length. 
3. SHORT SENTENCES: Keep every sentence under 12 words. Do not write long explanatory paragraphs.
4. DIRECT OUTPUT ONLY: Output ONLY the translated text. Do not wrap in quotes. Do not add intro text, markdown code blocks, or explanations.
</strict_rules>

<few-shot_examples>
<example>
<input>Aromas of graphite, earthy berry, dried cheese, fine oak and dense black fruits make for a supremely confident bouquet. The palate on this Cabernet-led blend is pure, forward and racy, with depth and structure. Flavors of coconutty oak blend with chocolate, blackberry and cassis, while the finish is ripe, long and satisfying, with just a touch of herbal essence. Drink through 2019.</input>
<target>This Cabernet blend smells of dark berries, oak, and pencil lead. It tastes of blackberry, dark currant, chocolate, and coconut. The aftertaste is warm and fruity with green herbs. Drink through 2019.</target>
</example>
<example>
<input>In addition to the blackberry base, minty herbs, leather and turned loam on the nose, this bottling offers a strong woody character, with cedar, sandalwood and pine needle aromas. The very dry black-currant fruit is awash in flavors of dill, savory black pepper and black olive. Tannins are sticky but not overly aggressive.</input>
<target>This wine smells of dark berries, mint, leather, and pine wood. The dry berry taste brings black pepper, dill, and black olives. It leaves a mild, puckery feel in your mouth.</target>
</example>
<example>
<input>A delicate floral perfume mingles with apple and lemon aromas that carry through to the palate. Lusciously ripe, with flavors of white peach and yellow cherry, it's brightened by soft pink-grapefruit acidity. Drink now.</input>
<target>Fresh flower, apple, and lemon smells lead into the taste. It tastes of juicy white peach and yellow cherry. A soft sour grapefruit kick keeps it crisp. Enjoy now.</target>
</example>
</few-shot_examples>"""

# record the start time and reset processing count for this run
start_time = time.time()
new_processed_count = 0

print(f"Starting execution for all {total_rows} rows...")

for idx, row in raw_df.iterrows():
    # skip rows that we already processed
    if idx in processed_ids:
        continue

    # clean the input string
    raw_review = str(row["input_text"]).strip()
    if not raw_review:
        continue
    # send the prompt to the AI translator
    try:
        response = ollama.chat(
            model="qwen2.5:7b", 
            messages=[
                # context prompt
                {"role": "system", "content": SYSTEM_PROMPT},
                # input to be translated
                {"role": "user", "content": f'Input to translate:\n"{raw_review}"'}
            ],
            options={
                # settings to keep model creativity low (so that it follows instructions more clearly)
                "temperature": 0.2,
                # cap memory window to help speed up processing
                "num_ctx": 2048
            }
        )
        # extract the text from the model response
        target_text = response['message']['content'].strip()
        # clean any accidental quotes, backticks, and whitespace
        target_text = re.sub(r'^[ "`\']+|[ "`\']+$', '', target_text)
        
        # write the row to disk in append mode (safe against crashes)
        single_row = pd.DataFrame([{"id": idx, "input_text": raw_review, "target_text": target_text}])
        single_row.to_csv(output_file, mode='a', header=False, index=False)
        
        new_processed_count += 1
        
        # every 100 rows, log the progress thus far
        # time passed, estimated time remaining
        if new_processed_count % 100 == 0:
            elapsed = time.time() - start_time
            rate = new_processed_count / elapsed
            total_done = len(processed_ids) + new_processed_count
            remaining_mins = (total_rows - total_done) / rate / 60
            print(f"Progress: {total_done}/{total_rows} ({rate:.2f} rows/sec) | Est. remaining: {remaining_mins:.1f} mins")
    # if theres an error with the ai system response, note the error and continue
    except Exception as e:
        print(f"Error on row {idx}: {e}")

print(f"\nExecution finished, full dataset saved to {output_file}")