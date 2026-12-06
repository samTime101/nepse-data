import asyncio
import json
from pathlib import Path

from nepse import AsyncNepse

STOCKMAP_PATH = Path(__file__).with_name("stockmap.json")

nepse = AsyncNepse()
nepse.setTLSVerification(False)


async def get_company_list():
    data = await nepse.getCompanyList()

    companies = {}
    for company in data:
        symbol = company.get("symbol")
        sector = company.get("sectorName")

        if symbol:
            symbol = symbol.replace("/", "_").upper()
            companies[symbol] = {"sector": sector}

    return dict(sorted(companies.items()))


async def main():
    companies = await get_company_list()
    STOCKMAP_PATH.write_text(
        json.dumps(companies, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(companies)} symbols to {STOCKMAP_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
