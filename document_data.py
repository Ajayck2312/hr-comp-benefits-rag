"""
Hardcoded 3-page HR Compensation & Benefits Handbook for ApexNova Technologies.
Each page is represented with explicit page numbers and section titles so the
FAISS RAG pipeline can cite exact pages and users can verify groundedness.
"""

from langchain_core.documents import Document

HANDBOOK_TITLE = "ApexNova Technologies — 2026 Compensation & Benefits Handbook"

PAGES = [
    {
        "page": 1,
        "section": "Base Compensation, Annual Merit Reviews, Variable Bonus & Equity",
        "content": """APEXNOVA TECHNOLOGIES — 2026 COMPENSATION & BENEFITS HANDBOOK
PAGE 1 OF 3: BASE COMPENSATION, ANNUAL MERIT REVIEWS, VARIABLE BONUS & EQUITY

1.1 Compensation Philosophy & Pay Bands
ApexNova Technologies targets the 60th percentile of the technology market for base salaries across all job levels (L1 through L6). Each role is assigned to a standardized pay band defined by a Minimum (0.80 compa-ratio), Midpoint (1.00 compa-ratio), and Maximum (1.20 compa-ratio). New hires are typically placed between 0.85 and 1.05 of the band midpoint based on relevant experience and internal equity. Base salary bands are benchmarked annually every October using Radford and Mercer survey data.

1.2 Annual Merit Review Cycle
Merit salary increases are reviewed once per year in February and take effect on April 1. Merit adjustments are based on two factors: the employee's annual performance rating (1 to 5 scale) and their current compa-ratio within the pay band.
- Rating 5 (Exceptional): 5.0% to 7.5% merit increase
- Rating 4 (Exceeds Expectations): 3.5% to 5.0% merit increase
- Rating 3 (Meets Expectations): 2.0% to 3.5% merit increase
- Rating 2 (Needs Improvement) or Rating 1 (Unsatisfactory): 0% merit increase
Eligibility Rules: Employees hired on or before September 30 are eligible for a full merit review. Employees hired between October 1 and January 14 receive a prorated merit increase based on full months worked. Employees hired on or after January 15 are not eligible for the April 1 merit cycle and will participate in the following year's cycle.

1.3 Short-Term Incentive (Annual Performance Bonus)
All regular full-time employees (minimum 30 hours/week) are eligible for the Annual Performance Bonus. Target bonus percentages by level are:
- L1 & L2 (Associate / Analyst): 8% of annual base salary
- L3 (Senior / Specialist): 12% of annual base salary
- L4 (Manager / Staff): 18% of annual base salary
- L5 (Senior Manager / Principal): 25% of annual base salary
- L6 (Director & Above): 35% of annual base salary
Actual Bonus Formula: Target Bonus x Company Performance Multiplier (0.50x to 1.50x, weighted 60% on Annual Recurring Revenue and 40% on Adjusted EBITDA) x Individual Performance Multiplier (0.00x for Rating 1, 0.50x for Rating 2, 1.00x for Rating 3, 1.15x for Rating 4, 1.25x for Rating 5). Bonuses are paid on March 15. An employee must be actively employed on the March 15 payout date to receive the bonus.

1.4 Equity & Restricted Stock Units (RSUs)
Full-time employees at level L3 and above receive RSU grants upon hire. Standard new-hire RSU grants vest over 4 years with a 1-year cliff (25% vests on the first anniversary of the vesting commencement date, followed by 6.25% every quarter thereafter for the remaining 3 years). Annual equity refresher grants are awarded in April exclusively to employees who earn a performance rating of 4 or 5 and have completed at least 12 months of continuous service.""",
    },
    {
        "page": 2,
        "section": "Health, Dental, Vision Insurance & Wellness Stipends",
        "content": """APEXNOVA TECHNOLOGIES — 2026 COMPENSATION & BENEFITS HANDBOOK
PAGE 2 OF 3: HEALTH, DENTAL, VISION INSURANCE & WELLNESS STIPENDS

2.1 Medical Insurance Plans & Coverage Effective Date
Medical, dental, and vision benefits take effect on the first day of the month following the employee's hire date (or on the hire date itself if the employee starts on the 1st of the month). Employees have 30 calendar days from their hire date or a Qualifying Life Event (QLE)—such as marriage, birth, adoption, or loss of other coverage—to enroll or modify elections.
ApexNova offers two national medical plan options:
A) Core PPO Plan:
- Monthly Employee Premium: $45 (Employee-Only), $110 (Employee + Spouse/Child), $180 (Family).
- Annual Deductible: $1,500 Individual / $3,000 Family.
- Coinsurance: Plan pays 80%, employee pays 20% after deductible.
- Out-of-Pocket Maximum: $4,500 Individual / $9,000 Family.
B) High-Deductible Health Plan (HDHP) with HSA:
- Monthly Employee Premium: $15 (Employee-Only), $55 (Employee + Spouse/Child), $95 (Family).
- Annual Deductible: $2,500 Individual / $5,000 Family.
- Coinsurance: Plan pays 85%, employee pays 15% after deductible.
- Out-of-Pocket Maximum: $4,000 Individual / $8,000 Family.
- Company HSA Contribution: ApexNova contributes $750/year for Employee-Only coverage or $1,500/year for Employee + Dependent/Family coverage. HSA funds are deposited in two equal installments: 50% on January 15 and 50% on July 15 (prorated for mid-year hires).

2.2 Dental & Vision Coverage
ApexNova covers 100% of the employee-only premium for Dental and Vision.
- Dental Plan: 100% coverage for preventive care (cleanings, X-rays, exams) with no deductible; 80% coverage for basic restorative care; 50% for major services up to a $2,500 annual maximum. Orthodontia is covered at 50% with a $2,000 lifetime maximum per covered person.
- Vision Plan: $15 copay for annual eye exam; $200 annual allowance toward prescription frames or contact lenses every 12 months.

2.3 Wellness, Home Office & Mental Health Benefits
- Wellness & Fitness Reimbursement: Up to $100 per month for gym memberships, fitness classes, meditation apps, or ergonomic equipment. Unused monthly amounts do not roll over.
- Home Office & Internet Stipend: Remote and hybrid employees receive $1,200 per calendar year ($100/month) paid through payroll to offset high-speed internet and workspace expenses.
- Employee Assistance Program (EAP): Confidential 24/7 support including up to 12 free mental health counseling sessions per employee (and per household member) per year, plus legal and financial consultations at no cost.""",
    },
    {
        "page": 3,
        "section": "Retirement (401k), Paid Time Off, Parental Leave & Tuition Assistance",
        "content": """APEXNOVA TECHNOLOGIES — 2026 COMPENSATION & BENEFITS HANDBOOK
PAGE 3 OF 3: RETIREMENT (401k), PAID TIME OFF, PARENTAL LEAVE & TUITION ASSISTANCE

3.1 401(k) Retirement Savings Plan
All employees aged 21 or older are eligible to participate in the ApexNova 401(k) plan. New hires are automatically enrolled at a 4% pre-tax contribution rate after 30 days of employment unless they opt out or select a different rate (pre-tax or Roth).
Company Match Formula:
- ApexNova matches 100% of the first 4% of eligible compensation contributed, PLUS 50% of the next 2% contributed.
- Maximum Company Match: 5.0% of eligible pay when the employee contributes at least 6.0%.
Vesting: All employee contributions and all employer matching contributions are 100% immediately vested from day one.

3.2 Paid Time Off (PTO) & Company Holidays
Regular full-time employees accrue PTO on a per-pay-period basis according to years of continuous service:
- 0 to 2 years of service: 18 days (144 hours) per year
- 3 to 5 years of service: 22 days (176 hours) per year
- 6+ years of service: 26 days (208 hours) per year
Carryover Policy: Up to 5 unused PTO days (40 hours) may be carried over into the next calendar year. Any accrued PTO above 40 hours remaining on December 31 is forfeited, except in states where law prohibits forfeiture (such as California).
Company Holidays: ApexNova observes 11 paid company holidays per year plus 2 paid Floating Holidays per calendar year (floating holidays do not carry over).

3.3 Paid Parental Leave
ApexNova provides 16 weeks of 100% paid Parental Leave for eligible birth, adoptive, and foster parents.
- Eligibility: Employees must have completed at least 90 calendar days of continuous employment prior to the start of leave.
- Usage Window: Leave must be taken within 12 months of the child's birth or placement and may be taken continuously or split into at most 2 separate blocks of at least 2 weeks each.

3.4 Tuition & Professional Certification Reimbursement
Full-time employees with at least 6 months of service and a performance rating of 3 or higher may receive up to $5,250 per calendar year (IRS tax-free limit) for accredited degree courses or job-related professional certifications.
- Requirements: Written manager approval prior to enrollment, and proof of a passing grade ("B" or better for graded courses, or "Pass" for certifications).
- Service Commitment: Employees who voluntarily resign within 12 months of receiving a tuition reimbursement payout must repay a prorated portion (1/12th per remaining month) of the reimbursed amount.""",
    },
]


def get_handbook_documents() -> list[Document]:
    """Return the 3-page handbook as LangChain Document objects with metadata."""
    return [
        Document(
            page_content=p["content"],
            metadata={
                "source": HANDBOOK_TITLE,
                "page": p["page"],
                "section": p["section"],
            },
        )
        for p in PAGES
    ]

