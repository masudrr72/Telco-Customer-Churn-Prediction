from dotenv import load_dotenv
from src.pipeline.training_pipeline import TrainPipeline

load_dotenv()

if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run_pipeline()
