
import asyncio

counter = 0
lock = asyncio.Lock()


async def increment():
    global counter

    async with lock:
        old_value = counter

        # 模拟一次异步切换
        await asyncio.sleep(0)

        counter = old_value + 1


async def main():
    global counter

    counter = 0

    await asyncio.gather(
        *(increment() for _ in range(100))
    )

    print(f"Expected: 100")
    print(f"Actual:   {counter}")


if __name__ == "__main__":
    asyncio.run(main())
