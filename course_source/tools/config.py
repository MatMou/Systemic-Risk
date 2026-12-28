"""Settings of the course. Edit this file, then run build_course.py and build_site.py."""

COURSE = "Systemic Risk"
TAGLINE = "Mechanisms, Measurement and Regulation"
AUTHOR = "Mathis Mourey"

# Shown in the headers of the PDFs. Leave empty to print the course name only.
COURSE_CODE = ""
ACADEMIC_YEAR = ""

# Policies of the syllabus. The section is left out as long as one of them is empty.
POLICIES = {"attendance": "", "late submission": "", "resit": "", "academic integrity": ""}

# GitHub repository (owner/name). Notebooks opened in Google Colab download their workbook from it.
# On GitHub Actions, the name of the repository that runs the workflow is used instead.
REPOSITORY = "MatMou/Systemic-Risk"
BRANCH = "main"

WEEKS = {
    1: "Foundations: leverage, common shocks and externalities",
    2: "Liquidity transformation and bank runs",
    3: "Solvency, information and the lender of last resort",
    4: "Fire sales and liquidity spirals",
    5: "Interbank networks and clearing payments",
    6: "Network structure and the limits of diversification",
    7: "Tail risk and CoVaR",
    8: "Expected capital shortfall: MES and SRISK",
    9: "Macroprudential regulation",
    10: "Stress testing and synthesis",
}

PARTS = [
    ("Foundations and bank runs", [1, 2, 3]),
    ("Fire sales and networks", [4, 5, 6]),
    ("Measurement with market prices", [7, 8]),
    ("Regulation and stress testing", [9, 10]),
]

BLURBS = {
    1: "How leverage amplifies a common shock, and why a bank's private choice of capital is too low for society.",
    2: "The deposit contract that insures depositors and invites a run, with Northern Rock in 2007.",
    3: "A unique threshold for runs, the illiquid but solvent bank, and Silicon Valley Bank in 2023.",
    4: "Why banks sell together, how prices amplify the first loss, and the sovereign bonds of European banks.",
    5: "Who pays whom when a bank fails: the clearing vector, default cascades and reconstructed exposures.",
    6: "Why a dense network absorbs small shocks and spreads large ones, and how to simulate it.",
    7: "Value at risk, quantile regression and the tail of the market when one industry is in distress.",
    8: "Marginal expected shortfall, dynamic volatility and the capital a bank would lack in a crisis.",
    9: "Which instrument corrects which failure: risk weights, systemic surcharges and the credit gap.",
    10: "Scenario, second-round losses and reverse stress tests, with the 2025 EU-wide stress test.",
}

# Mechanism or tool of the week (used for the small charts).
SIGNS = {1: "shock", 2: "run", 3: "run", 4: "spiral", 5: "network", 6: "network", 7: "tail", 8: "tail", 9: "buffer", 10: "buffer"}

# Core readings: keys of plan/references.bib.
READINGS = {
    1: ["freixas2015", "benoit2017", "brunnermeier2013", "haldane2011"],
    2: ["diamond1983", "shin2009"],
    3: ["rochet2004", "goldstein2005", "jiang2024", "fed2023svb"],
    4: ["greenwood2015", "adrianshin2010", "brunnermeier2009"],
    5: ["eisenberg2001", "rogers2013", "upper2011", "hurd2016"],
    6: ["allen2000", "acemoglu2015", "gai2010", "glasserman2016"],
    7: ["adrian2016", "koenker1978", "danielsson2016"],
    8: ["acharya2017", "brownlees2017", "benoit2017"],
    9: ["hanson2011", "bcbs187", "bcbsrbc40", "hamilton2018"],
    10: ["borio2014", "ebastress", "glasserman2015", "upper2011"],
}
