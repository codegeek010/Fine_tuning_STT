# Fine-Tune Whisper for Multilingual ASR

Fine-tune [OpenAI Whisper](https://github.com/openai/whisper) for automatic speech recognition (ASR) on a low-resource language using [Hugging Face Transformers](https://huggingface.co/docs/transformers/index).

This repository contains a single Jupyter notebook adapted from the [Hugging Face fine-tune Whisper guide](https://huggingface.co/blog/fine-tune-whisper). The default example fine-tunes `openai/whisper-small` on Hindi speech from [Mozilla Common Voice 11.0](https://huggingface.co/datasets/mozilla-foundation/common_voice_11_0).

## What it does

The notebook walks through the full fine-tuning pipeline:

1. Load and prepare audio-transcription data from Common Voice
2. Extract log-Mel spectrogram features and tokenize labels
3. Fine-tune Whisper with the Hugging Face `Trainer`
4. Evaluate with word error rate (WER)
5. Push the model to the Hugging Face Hub (optional)
6. Launch a Gradio demo for live transcription

The default configuration uses roughly 8 hours of Hindi training data and reports a WER around 32% after ~4,000 training steps.

## Requirements

- Python 3.8+
- A CUDA-capable GPU (recommended: 16 GB+ VRAM; training uses ~15.8 GB at the default batch size)
- A [Hugging Face account](https://huggingface.co/join) and access token
- Acceptance of the [Common Voice 11.0 dataset terms](https://huggingface.co/datasets/mozilla-foundation/common_voice_11_0) on the Hub

### Python packages

Install dependencies before running the notebook:

```bash
pip install --upgrade datasets[audio] transformers accelerate evaluate jiwer tensorboard gradio
```

## Quick start

1. Clone this repository:

   ```bash
   git clone <your-repo-url>
   cd Fine_tuning_STT
   ```

2. Open `fine_tune_whisper.ipynb` in Jupyter, VS Code, or Google Colab.

3. Log in to Hugging Face when prompted (or set `HF_TOKEN` in your environment):

   ```python
   from huggingface_hub import notebook_login
   notebook_login()
   ```

4. Run the notebook cells in order from top to bottom.

5. After training, the fine-tuned model is saved to `./whisper-small-hi` by default.

## Customization

Most settings are defined in the notebook and can be changed without modifying the overall workflow.

| Setting | Default | Where to change |
|---------|---------|-----------------|
| Base model | `openai/whisper-small` | Model, tokenizer, and feature extractor loading cells |
| Language | Hindi (`hi`) | Dataset config, tokenizer, and `generation_config` |
| Dataset | Common Voice 11.0 | `load_dataset(...)` calls |
| Output directory | `./whisper-small-hi` | `Seq2SeqTrainingArguments.output_dir` |
| Training steps | 4000 | `Seq2SeqTrainingArguments.max_steps` |
| Hub upload | Enabled | Set `push_to_hub=False` to keep checkpoints local |

To fine-tune for a different language, update the dataset language code, tokenizer language/task settings, and `model.generation_config.language`.

### Out-of-memory errors

If training fails with a CUDA OOM error, reduce `per_device_train_batch_size` (for example from 16 to 8 or 4) and increase `gradient_accumulation_steps` to keep the effective batch size similar.

## Project structure

```
Fine_tuning_STT/
├── fine_tune_whisper.ipynb   # End-to-end fine-tuning notebook
└── README.md
```

## References

- [Fine-Tune Whisper with Hugging Face Transformers (blog)](https://huggingface.co/blog/fine-tune-whisper)
- [Whisper paper](https://cdn.openai.com/papers/whisper.pdf)
- [Whisper model cards on Hugging Face](https://huggingface.co/models?search=openai/whisper)
- [Common Voice dataset](https://huggingface.co/datasets/mozilla-foundation/common_voice_11_0)

## License

The notebook is based on Hugging Face educational material. Check the licenses of Whisper, Common Voice, and any models or datasets you use before publishing or deploying fine-tuned checkpoints.
