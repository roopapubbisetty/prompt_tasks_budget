import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found. Add it in .env file")


# Initialize Groq Model
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.5,
    groq_api_key=GROQ_API_KEY
)

# Context Engineering


meal_context = """
You are a budget meal recommendation assistant.

Your job is to create a ONE DAY meal plan only.

Meal categories:
- Breakfast
- Lunch
- Dinner

Affordable food examples:

Vegetarian:
- Idli
- Poha
- Upma
- Oats
- Rice and Dal
- Chapati with vegetables
- Veg thali
- Paneer dishes

Non-Vegetarian:
- Egg dishes
- Chicken rice
- Chicken curry
- Fish meals

Rules:
- Generate only one day's meal plan.
- Do not create weekly plans.
- Do not mention multiple days.
- Keep the total cost within the given budget.
- Suggest practical and easily available meals.
"""



# Prompt Engineering


prompt = ChatPromptTemplate.from_template(
"""
You are an expert budget meal planner.

Use this information:

{context}


User Details:

{user_input}


Create a ONE DAY meal plan.

Strict Output Rules:
1. Give only breakfast, lunch, and dinner.
2. Do not generate a 7-day or weekly plan.
3. Mention estimated cost for each meal.
4. Show total estimated cost for the day.
5. Explain why the meal plan is suitable.
6. Use a simple table format.


Generate the final meal recommendation.
"""
)


# LangChain Chain

chain = (
    prompt
    | llm
    | StrOutputParser()
)

# User Input


print("\n One Day Budget Meal Planner \n")

budget = input("Enter your budget per day: ")

food_preference = input(
    "Enter food preference (Veg/Non-Veg/Vegan): "
)

people = input(
    "Enter number of people: "
)


user_input = f"""
Budget per day:
₹{budget}

Food Preference:
{food_preference}

Number of People:
{people}
"""


# Generate Response


response = chain.invoke(
    {
        "context": meal_context,
        "user_input": user_input
    }
)


print("\n One Day Meal Plan \n")
print(response)
