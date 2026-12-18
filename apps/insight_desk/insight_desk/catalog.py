"""What the desk can look up: development indicators (Our World in Data charts) and African countries.

Every chart name below was checked on 2026-12-18 against https://ourworldindata.org/grapher/<chart>.metadata.json;
the data behind most of them is the World Bank's World Development Indicators, republished as plain CSV.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Indicator:
    id: str
    chart: str  # the Our World in Data chart name
    title: str
    unit: str
    topic: str


INDICATORS: dict[str, Indicator] = {
    item.id: item
    for item in (
        Indicator("mobile_subscriptions", "mobile-cellular-subscriptions-per-100-people", "Mobile phone subscriptions", "per 100 people", "digital"),
        Indicator("internet_users", "share-of-individuals-using-the-internet", "Share of the population using the internet", "% of population", "digital"),
        Indicator("gdp_per_capita", "gdp-per-capita-worldbank", "GDP per capita (PPP)", "international-$ in 2021 prices", "economy"),
        Indicator("inflation", "inflation-of-consumer-prices", "Inflation of consumer prices", "annual %", "economy"),
        Indicator("unemployment", "unemployment-rate", "Unemployment rate", "% of labour force", "economy"),
        Indicator("extreme_poverty", "share-of-population-in-extreme-poverty", "Share of the population in extreme poverty", "%", "economy"),
        Indicator("electricity_access", "share-of-the-population-with-access-to-electricity", "Access to electricity", "% of population", "energy"),
        Indicator("clean_cooking", "access-to-clean-fuels-and-technologies-for-cooking", "Access to clean fuels for cooking", "% of population", "energy"),
        Indicator("co2_per_capita", "co-emissions-per-capita", "CO2 emissions per person", "tonnes per person", "energy"),
        Indicator("life_expectancy", "life-expectancy", "Life expectancy at birth", "years", "health"),
        Indicator("child_mortality", "child-mortality", "Child mortality (under 5)", "deaths per 100 live births", "health"),
        Indicator("maternal_mortality", "maternal-mortality", "Maternal mortality ratio", "deaths per 100,000 live births", "health"),
        Indicator("fertility", "children-per-woman-un", "Fertility rate", "births per woman", "people"),
        Indicator("population", "population", "Population", "people", "people"),
        Indicator("urban_share", "share-of-population-urban", "Share of the population living in cities", "% of population", "people"),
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


def country_code(value: str) -> str:
    """An ISO3 code from a code or a name ("ng"/"NGA"/"Nigeria" all work for Nigeria). Raises ``ValueError``."""
    text = value.strip()
    upper = text.upper()

    if upper in COUNTRIES:
        return upper

    by_name = {name.lower(): code for code, name in COUNTRIES.items()}
    aliases = {"ivory coast": "CIV", "drc": "COD", "dr congo": "COD", "swaziland": "SWZ", "cabo verde": "CPV", "the gambia": "GMB"}
    found = by_name.get(text.lower()) or aliases.get(text.lower())

    if found is None:
        raise ValueError(f"Unknown African country {value!r}. Use an ISO3 code such as NGA, KEN, GHA or ZAF.")

    return found
