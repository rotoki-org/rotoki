from rotoki import Message


class User(Message):
    name: str


user_1 = User(name="user_1")
print(user_1)
print(user_1.name)
print(user_1.encode())
print(user_1.decode(user_1.encode()))
