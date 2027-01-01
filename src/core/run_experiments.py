from src.core.llm_client import LLMClient
from src.core.model_pipeline import load_model
#from src.strategies.baseline import run_baseline


def main():
    # Load the model
    model_id = "" # Speicify the model ID
    quantization = False # Specify whether to use quantizatino
    generation_pipeline = load_model(model_id, quantization)

    llm = LLMClient(generation_pipeline=generation_pipeline)

    # For each profile in profile.csv or sample_profile.csv
        # run_baseline(profile, llm)

        # Identically, the other strategies can be called for each profile
        # run_fairness(profile, llm) -> ParsedOutput

        # run_multi_agent(profile, llm) -> ParsedOutput

        # The return datatype may change during implementation

        # Then save the result as a ExperimentResult and save the output

if __name__ == "__main__":
    main()