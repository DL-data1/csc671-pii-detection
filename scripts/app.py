"""
Gradio web interface for the PII detection project.

This app provides a simple browser-based demo for the trained
DistilBERT PII detection model.

The user enters text and clicks the "Detect PII" button.
The app then:

1. Runs the PII detection model.
2. Displays detected PII spans in highlighted form.
3. Shows the detected entities as JSON.
4. Displays a redacted version of the input text.

Run from the project root with:

    python scripts/app.py

The browser interface will normally be available at:

    http://127.0.0.1:7860
"""
# AI Assistance Disclosure:
# OpenAI's ChatGPT was used to assist with code development,
# debugging, implementation guidance, and code explanation.
# I reviewed what GPT made and understood.



import gradio as gr

from predict import predict, highlight_text, redact_text




MODEL_PATH = "models/uncased"  # final model (#8); unzip the ckpt-uncased-v1 release into models/


def run_detection(text):
    entities, processed, total = predict(MODEL_PATH, text)

    json_entities = []

    for entity in entities:
        json_entities.append({
            "type": entity["type"],
            "text": text[entity["start"]:entity["end"]],
            "start": entity["start"],
            "end": entity["end"]
        })

    highlighted = highlight_text(text, entities)
    redacted = redact_text(text, entities)

    return highlighted, json_entities, redacted


with gr.Blocks(title="PII Detection Demo") as demo:
    gr.Markdown("# PII Detection Demo")
    gr.Markdown(
        "Enter text below to detect personally identifiable information."
    )

    input_text = gr.Textbox(
        label="Input text",
        lines=6,
        placeholder="My name is John Smith and my email is john@example.com."
    )

    detect_button = gr.Button("Detect PII")

    highlighted_output = gr.Textbox(
        label="Highlighted PII",
        lines=6
    )

    json_output = gr.JSON(
        label="JSON Output"
    )

    redacted_output = gr.Textbox(
        label="Redacted Text",
        lines=6
    )

    detect_button.click(
        fn=run_detection,
        inputs=input_text,
        outputs=[
            highlighted_output,
            json_output,
            redacted_output
        ]
    )


if __name__ == "__main__":
    demo.launch()