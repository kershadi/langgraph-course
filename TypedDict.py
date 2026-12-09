from typing import TypedDict

class Customer(TypedDict):
    name: str
    age: int
    balance: float

customer1: Customer = {
    "name": "John",
    "age": 45,
    "balance": 5000.50
}

print (customer1)

customer2: Customer = {
    "name": "John",
    "age": "forty five",
    "balance": 5000.50
}

print (customer2)