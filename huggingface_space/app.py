#!/usr/bin/env python3
"""
Hugging Face Space app for TinyRecursiveInference.

This creates a Gradio interface for running inference with TRM models.
"""

import os
import sys
import gradio as gr
from pathlib import Path

# Add parent directory to path if running from Space
if not os.path.exists("tiny_recursive_inference"):
    # In HF Space, code should be in the same directory
    sys.path.insert(0, ".")

try:
    from tiny_recursive_inference.gradio_app import create_gradio_interface
    from tiny_recursive_inference.model_loader import load_trm_checkpoint
    HAS_TRI = True
except ImportError:
    HAS_TRI = False
    print("WARNING: TinyRecursiveInference not found. Using placeholder interface.")


def create_space_interface():
    """Create Gradio interface for Hugging Face Space."""

    if HAS_TRI:
        # Use the full TinyRecursiveInference Gradio interface
        # Load default model from environment or HF Hub
        checkpoint_path = os.getenv("MODEL_CHECKPOINT", "your-username/trm-model")

        try:
            interface = create_gradio_interface(
                checkpoint_path=checkpoint_path,
                share=False,
                server_name="0.0.0.0",
                server_port=7860,
            )
            return interface
        except Exception as e:
            print(f"Error loading model: {e}")
            return create_placeholder_interface(error=str(e))
    else:
        return create_placeholder_interface()


def create_placeholder_interface(error=None):
    """Create placeholder interface if TRI is not available."""

    def placeholder_fn(input_text):
        if error:
            return f"Error: {error}\n\nPlease ensure the model checkpoint is available."
        return "TinyRecursiveInference not installed. This is a placeholder interface."

    with gr.Blocks(title="TRM Demo") as demo:
        gr.Markdown("# Tiny Recursion Model Demo")

        if error:
            gr.Markdown(f"⚠️ **Error loading model**: {error}")
        else:
            gr.Markdown("⚠️ **TinyRecursiveInference not installed**")

        gr.Markdown("""
        This Space demonstrates the Tiny Recursion Model (TRM).

        **To run this Space**:
        1. Upload the TinyRecursiveInference code to this Space
        2. Set the MODEL_CHECKPOINT environment variable
        3. Ensure all dependencies are installed

        See the [GitHub repository](https://github.com/HarleyCoops/TinyRecursiveInference) for details.
        """)

        with gr.Row():
            input_box = gr.Textbox(label="Input", placeholder="Model not loaded")
            output_box = gr.Textbox(label="Output")

        gr.Button("Run").click(
            fn=placeholder_fn,
            inputs=[input_box],
            outputs=[output_box]
        )

    return demo


if __name__ == "__main__":
    # Create and launch interface
    demo = create_space_interface()

    # Launch with settings appropriate for HF Spaces
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
