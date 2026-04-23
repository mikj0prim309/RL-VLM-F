import os

def gpt4v_infer(query_prompt, summary_prompt, img_path):
    """Offline stub for GPT4-vision inference.
    Online API usage is disabled in this repository; cached labels should be used instead.
    Returns -1 to indicate no online inference performed.
    """
    print("gpt4v_infer: online GPT4v calls disabled. Using cached labels only.")
    return -1


def gpt4v_infer_2(query_prompt, summary_prompt, img1_path, img2_path):
    """Offline stub for GPT4-vision two-image inference."""
    print("gpt4v_infer_2: online GPT4v calls disabled. Using cached labels only.")
    return -1


def extract_answer(vision_response, summary_prompt, temperature=0):
    return -1


if __name__ == "__main__":
    print("gpt4_infer module loaded in offline mode. No API calls will be made.")