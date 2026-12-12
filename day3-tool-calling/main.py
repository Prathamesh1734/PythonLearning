from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()


# 1. Define plain Python functions with clear type hints and docstrings
def get_product_price(product_name: str) -> dict:
    """Look up the current price of a product in INR.

    Args:
        product_name: The name of the product (e.g., 'keyboard', 'mouse', 'monitor').
    """
    catalog = {"keyboard": 4500, "mouse": 2200, "monitor": 18500}
    price = catalog.get(product_name.lower())
    if price is None:
        return {"error": f"product '{product_name}' not found"}
    print(f"[tool excuted] get_product_price('{product_name}') -> Rs.{price}")
    return {"product": product_name, "price_inr": price}


def apply_discount(amount: float, percent: float) -> float:
    """Calculate the final price after applying a percentage discount.

    Args:
        amount: Original price before discount.
        percent: Discount percentage (e.g., 15 for 15%).
    """
    final_price = round(amount * (1 - percent / 100), 2)
    print(f"[tool executed] apply_discount({amount}), {percent}% -> Rs.{final_price}")
    return final_price


# 2. Pass the functions directly to the model
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="how much would a keyboard and a mouse cost together if i have a 15% off coupon?",
    config=types.GenerateContentConfig(tools=[get_product_price, apply_discount]),
)

print("\nFinal answer:")
print(response.text)
