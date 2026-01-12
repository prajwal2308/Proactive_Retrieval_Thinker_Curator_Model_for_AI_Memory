import httpx
import asyncio

async def check():
    client = httpx.AsyncClient(timeout=5)
    try:
        r = await client.get('http://localhost:8000/')
        print('✅ Backend is running')
        await client.aclose()
        return True
    except Exception as e:
        print(f'❌ Backend is not running: {e}')
        await client.aclose()
        return False

if __name__ == "__main__":
    asyncio.run(check())




