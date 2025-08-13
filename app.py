import streamlit as st 
from phi.agent import Agent
from phi.model.google import Gemini
from phi.tools.duckduckgo import DuckDuckGo
from google.generativeai import upload_file, get_file
import google.generativeai as genai
import time
from pathlib import Path
import tempfile
from dotenv import load_dotenv
import os

def main():
    # Page configuration
    st.set_page_config(
        page_title="Financial Video Analysis",
    )

    st.title("Financial Video Analysis")
    
    # st.write(
    #     "This app utilizes artificial intelligence to assist financial analysts, investors, and researchers "
    #     "in analyzing finance-related videos to gain market and economic insights. "
    #     "With integrated Agentic AI and web search features, it supports informed decision-making "
    #     "in finance and investment."
    # )

    st.write(
        "This app uses artificial intelligence to help financial analysts, investors, and researchers "
        "analyze finance-related videos, providing clear market, economic, and investment insights to "
        "support informed decision-making."
    )

    # Input API key through Streamlit UI
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    # Configure the API key
    genai.configure(api_key=api_key)

    @st.cache_resource
    def initialize_agent():
        return Agent(
            name="Financial Video Summarizer",
            model=Gemini(id="gemini-2.0-flash-exp"),
            tools=[DuckDuckGo()],
            markdown=True,
        )

    # Initialize the agent
    try:
        multimodal_Agent = initialize_agent()
    except Exception as error:
        st.error("Failed to initialize the AI agent. Please check your API Key.")
        st.stop()

    # File uploader
    video_file = st.sidebar.file_uploader(
        "Upload a Finance-related Video File for AI Analysis:",
        type=['mp4', 'mov', 'avi'],
        help="Upload a finance-related video for AI-based analysis"
    )

    if video_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_video:
            temp_video.write(video_file.read())
            video_path = temp_video.name

        st.video(video_path, format="video/mp4", start_time=0)

        user_query = st.text_area(
            "What financial insights are you seeking from the video?",
            placeholder="Ask anything about the video content, e.g., market trends, stock analysis, economic forecasts.",
            help="Provide specific questions or insights you want from the video."
        )

        if st.button("Analyse Video", key="analyze_video_button"):
            if not user_query:
                st.warning("Please enter a question or insight to analyze the video.")
            else:
                try:
                    with st.spinner("Processing video and gathering financial insights..."):
                        # Upload and process video file
                        processed_video = upload_file(video_path)
                        while processed_video.state.name == "PROCESSING":
                            time.sleep(1)
                            processed_video = get_file(processed_video.name)

                        # Prompt generation for financial analysis
                        analysis_prompt = (
                            f"""
                            Analyze the uploaded finance-related video for market, economic, and investment insights.
                            Respond to the following query using video insights and supplementary web research:
                            {user_query}

                            Provide a detailed, clear, and actionable financial analysis.
                            """
                        )

                        # AI agent processing
                        response = multimodal_Agent.run(analysis_prompt, videos=[processed_video])

                    # Display the result
                    st.subheader("Financial Analysis Result")
                    st.markdown(response.content)

                except Exception as error:
                    error_message = str(error)
                    if "API_KEY_INVALID" in error_message:
                        st.error("The provided API key is invalid. Please check and enter a valid key.")
                    else:
                        st.error("An unexpected error occurred during analysis. Please try again later.")
                finally:
                    # Clean up temporary video file
                    Path(video_path).unlink(missing_ok=True)
    else:
        st.info("Please upload a finance-related video file to proceed.")

# Run the app
if __name__ == "__main__":
    main()
