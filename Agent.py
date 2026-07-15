from dotenv import load_dotenv

load_dotenv()

from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent


@tool
def get_weather(city: str) -> str:
    """Returns weather information for a city.""" ##tools

    weather_data = {
        "hyderabad": "🌤️ Hyderabad: 33°C, Partly Cloudy",
        "bangalore": "🌦️ Bangalore: 25°C, Light Rain",
        "chennai": "☀️ Chennai: 36°C, Sunny",
        "delhi": "🌥️ Delhi: 31°C, Cloudy",
        "mumbai": "🌧️ Mumbai: 29°C, Heavy Rain",
    }

    return weather_data.get(
        city.lower(),
        f"No weather information available for {city}."
    )


llm = ChatGroq(
    model="llama-3.3-70b-versatile"
)

agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="You are a helpful weather assistant."
)

print("=" * 50)
print("Weather Agent")
print("=" * 50)

while True:
    query = input("You: ")

    if query.lower() == "exit":
        break

    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": query
                }
            ]
        }
    )

    print("\nAgent:", response["messages"][-1].content)