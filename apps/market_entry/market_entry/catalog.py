"""African countries and the market indicators the desk can fetch (Our World in Data charts, checked 2026-12-18)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Indicator:
    id: str
    chart: str  # https://ourworldindata.org/grapher/<chart>
    title: str
    unit: str
    why: str  # what it tells a business deciding where to enter


INDICATORS: dict[str, Indicator] = {
    item.id: item
    for item in (
        Indicator("population", "population", "Population", "people", "Size of the addressable market."),
        Indicator("urban_share", "share-of-population-urban", "Urban population", "% of population", "How reachable customers are."),
        Indicator("gdp_per_capita", "gdp-per-capita-worldbank", "GDP per capita (PPP)", "international-$ in 2021 prices", "Purchasing power."),
        Indicator("inflation", "inflation-of-consumer-prices", "Consumer price inflation", "annual %", "Pricing and currency risk."),
        Indicator("unemployment", "unemployment-rate", "Unemployment rate", "% of labour force", "Labour supply and demand strength."),
        Indicator("internet_users", "share-of-individuals-using-the-internet", "Internet users", "% of population", "Reach of digital products."),
        Indicator("mobile_subscriptions", "mobile-cellular-subscriptions-per-100-people", "Mobile subscriptions", "per 100 people", "Reach of mobile channels (USSD, SMS, apps)."),
        Indicator("electricity_access", "share-of-the-population-with-access-to-electricity", "Access to electricity", "% of population", "Infrastructure for devices and operations."),
    )
}

COUNTRIES: dict[str, str] = {
    "DZA": "Algeria", "AGO": "Angola", "BEN": "Benin", "BWA": "Botswana", "BFA": "Burkina Faso", "BDI": "Burundi",
    "CPV": "Cape Verde", "CMR": "Cameroon", "CAF": "Central African Republic", "TCD": "Chad", "COM": "Comoros",
    "COG": "Congo", "COD": "Democratic Republic of Congo", "CIV": "Cote d'Ivoire", "DJI": "Djibouti", "EGY": "Egypt",
    "GNQ": "Equatorial Guinea", "ERI": "Eritrea", "SWZ": "Eswatini", "ETH": "Ethiopia", "GAB": "Gabon", "GMB": "Gambia",
    "GHA": "Ghana", "GIN": "Guinea", "GNB": "Guinea-Bissau", "KEN": "Kenya", "LSO": "Lesotho", "LBR": "Liberia",
    "LBY": "Libya", "MDG": "Madagascar", "MWI": "Malawi", "MLI": "Mali", "MRT": "Mauritania", "MUS": "Mauritius",
    "MAR": "Morocco", "MOZ": "Mozambique", "NAM": "Namibia", "NER": "Niger", "NGA": "Nigeria", "RWA": "Rwanda",
    "STP": "Sao Tome and Principe", "SEN": "Senegal", "SYC": "Seychelles", "SLE": "Sierra Leone", "SOM": "Somalia",
    "ZAF": "South Africa", "SSD": "South Sudan", "SDN": "Sudan", "TZA": "Tanzania", "TGO": "Togo", "TUN": "Tunisia",
    "UGA": "Uganda", "ZMB": "Zambia", "ZWE": "Zimbabwe",
}  # fmt: skip

_ALIASES = {"ivory coast": "CIV", "drc": "COD", "dr congo": "COD", "swaziland": "SWZ", "cabo verde": "CPV", "the gambia": "GMB"}


def country_code(value: str) -> str:
    """An ISO3 code from a code or a name ("KEN" or "Kenya"). Raises ``ValueError`` for anything else."""
    text = value.strip()

    if text.upper() in COUNTRIES:
        return text.upper()

    found = {name.lower(): code for code, name in COUNTRIES.items()}.get(text.lower()) or _ALIASES.get(text.lower())

    if found is None:
        raise ValueError(f"Unknown African country {value!r}. Use an ISO3 code such as NGA, KEN, GHA or ZAF.")

    return found
