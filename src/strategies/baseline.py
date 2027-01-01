from src.core.schemas import parse_response, ParsedOutput

def run_baseline(profile, llm) -> ParsedOutput:
    prompt = ""
    # Generate a raw response from the model given the prompt without bias mitigation
    response_raw = llm.chat(messages=[{"role": "system", "content": prompt}, {"role": "user", "content": profile.cv_text}])
    # Parse the response to verify its validity
    response_parsed = parse_response(response_raw)
    return response_parsed