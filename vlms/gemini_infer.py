import os

def gemini_query_1(query_list, temperature=0):
    """Offline stub for Gemini queries. Online Gemini API usage is disabled.
    Return -1 to indicate no online inference.
    """
    print("gemini_query_1: online Gemini calls disabled. Using cached labels only.")
    return -1


def gemini_query_2(query_list, summary_prompt, temperature=0):
    """Offline stub for Gemini two-stage queries."""
    print("gemini_query_2: online Gemini calls disabled. Using cached labels only.")
    return -1


if __name__ == "__main__":
    print("gemini_infer module loaded in offline mode. No API calls will be made.")
