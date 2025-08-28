from dataclasses import dataclass

@dataclass
class ModelConfig:
    summarizer_model: str = "facebook/bart-large-cnn"
    sentiment_model: str = "distilbert-base-uncased-finetuned-sst-2-english"
    device: str = "cpu"

@dataclass
class PipelineConfig:
    batch_size: int = 16
    max_samples: int | None = None
