# CS329H project guidance (course text)

The course's project guidance as shared by Ivan on 2026-10-29. The words are the course's own; only the Markdown
headings and list markers were added. The grading rubric below is what the pre-analysis plan (Nov 4) and the final
manuscript and code (Dec 3) are scored against. How the course material maps onto this project is in
`docs/course-connections.md`.

## Project Guidance

You may work individually, in pairs, or triples. Triples need to submit a contribution statement listing the
contributions of each group member along with their final submission. Your project should demonstrate understanding of
course concepts and their application to a research question or practical problem of your choosing.

Make it Yours! Preferences are contextual, and you have a lot of context. This course encourages you to explore topics
that genuinely interest you within the domain of Machine Learning from Human Preferences.

During the semester, you have each week (by Sunday end of day) the opportunity to submit an imaginary abstract.
Selected ones will be discussed in class and you will receive a brief written feedback.

In general, the class does not provide compute or language model credits. We will try to help if you make your case in
office hours.

## Deliverables & Grading

Your group will submit the following via gradescope

- Pre-Analysis Plan (30% of the project score) - Due: November 4
- Final Manuscript (60% of the project score) - Due: December 3
- Code (10% of the project score) - Due: December 3

All submissions should be submitted as PDF and attach a .zip for code. (Exceptions are possible for sensitive data and
code, please discuss with the course staff via Ed).

## Topics

You are free to choose any topic that relates to learning from human preferences. Possible directions include:

- Novel applications of preference learning to new domains
- Comparative studies of different choice or preference learning methods
- Investigations of preference heterogeneity or aggregation
- Active learning strategies for preference data
- RLHF variations or improvements
- Assistance games in specific contexts
- Preference modeling with limited data
- Inversion problems, and bias corrections

## Pre-Analysis Plan (30%)

Due: November 4

The pre-analysis plan includes everything except experiments. This allows you to receive feedback before conducting
substantial experimental work.

### Content Requirements (20%)

**Overview & Motivation (6%)**
- Clear problem statement and research question
- Explicit connection to course topics (cite relevant lectures/chapters)
- Realistic scope for a 1-2 person team
- Justification for why this problem matters

**Literature Review (6%)**
- Survey of at least 3 relevant papers
- Identification of gap, limitation, or opportunity your project addresses
- Clear positioning relative to existing work
- How your work builds on or differs from prior research

**Proposed Methods & Analysis (6%)**
- Detailed description of your approach
- Connection to course material
- Expected experimental setup or analysis plan
- Data sources or simulation approach
- Evaluation metrics you plan to use

**Timeline & Responsibilities (2%)**
- Week-by-week milestones from Nov 5 to Dec 3
- For pairs: clear division of responsibilities
- Identified risks and mitigation strategies

### Formatting (10%)

- Follow NeurIPS 2025 format
- Recommended length: 3-4 pages excluding references. Additional content may go into an Appendix section at the end of
  the plan.
- Clear writing, logical organization

## Final Manuscript (60%)

Due: December 3.

### Content Requirements (50%)

**Introduction & Background (10%)**
- Motivation and problem context
- Clear research question or hypothesis
- Relevant background on preference learning concepts
- Brief literature overview

**Methods (15%)**
- Detailed explanation of your approach
- Connection to course material
- Clear description of algorithms, experiments, or analyses
- Reproducibility: enough detail for others to replicate

**Results & Discussion (20%)**
- Comprehensive presentation with appropriate visualizations
- Analysis of findings
- Comparison to baselines or existing work where applicable
- Honest discussion of limitations
- What worked? What didn't? What did you learn?

**Conclusion & Future Work (5%)**
- Summary of key contributions
- Implications for the field
- Specific directions for future investigation

### Formatting (10%)

- Follow NeurIPS 2025 format strictly
- Maximum 8 pages excluding references
- High quality figures and tables
- Clear, precise academic writing

## Code Submission (10%)

Due: December 3

All projects must include well-documented, reproducible code submitted via your GitHub repository.

### Documentation (5%)

**README Requirements (2%)**
- Clear instructions for environment setup and dependencies
- Step-by-step guide to reproduce your results
- Description of repository structure and file organization
- Expected runtime and computational requirements
- Links to any required datasets or instructions for data generation

**Code Documentation (2%)**
- Meaningful variable and function names
- Docstrings for all major functions and classes
- Inline comments explaining non-obvious logic
- Clear separation of concerns (data processing, model training, evaluation, visualization)

**Reproducibility (1%)**
- Requirements.txt or environment.yml with exact package versions
- Random seeds set for all stochastic processes
- Scripts or notebooks that run end-to-end without modification
- Clear indication of which scripts produce which results/figures in the paper

### Functionality (5%)

**Code Quality (2%)**
- Follows consistent coding style
- No major bugs or errors when running provided instructions
- Efficient implementation (no obviously inefficient operations)
- Modular design with reusable components

**Completeness (2%)**
- All experiments from the paper are reproducible
- All figures and tables can be regenerated
- Baseline implementations included where applicable
- Data preprocessing and cleaning scripts included

**Usability (1%)**
- Code can be run by someone other than the authors
- Clear error messages and input validation
- Example usage provided
- Reasonable execution time with provided instructions

We will assess:
- Can we set up the environment using your instructions?
- Can we reproduce your main results within a reasonable tolerance?
- Is the code well-organized and understandable?
- Are the methods clearly implemented and documented?

Note: While we don't expect production-quality code, we do expect research-quality code that allows others to
understand, verify, and build upon your work. This is essential for scientific reproducibility and is increasingly
expected in ML research.

### Tips for Code Submission

- Start organizing your code early, don't wait until the deadline
- Test your setup instructions on a fresh environment (ask your partner or a classmate to try)
- Use version control throughout your project, not just at the end
- Comment as you code, not retrospectively
- Include a "quickstart" option that runs a small-scale version of your experiments
- For computationally expensive experiments, consider providing pre-computed results alongside the code to reproduce
  them

### Code Reuse and Attribution

- Clearly mark any code adapted from external sources with comments
- Include licenses for any third-party code you use
- If you build on existing implementations, explain your modifications
- Original implementation is valued, but thoughtful adaptation and extension is also acceptable when properly
  attributed

## Project Timeline

- Weeks 1-2: Several abstract brainstorming exercises to let you iterate through ideas
- Throughout quarter: Office Hours available for discussing topics and getting feedback
- Nov 4: Pre-analysis plan due
- Nov 5 - Dec 3: Conduct experiments and finalize analysis
- December 3: Final manuscript and code due

## Submission Instructions

Submit to gradescope

Include in your submission:
- PDF of pre-analysis plan/manuscript
- Link to code repository

## Tips for Success

**For individuals:** Choose a well-scoped question you can explore thoroughly. Consider empirical analysis of existing
methods or focused theoretical contribution.

**For pairs:** Leverage complementary skills (e.g., one person focuses on implementation, another on experiments; or
split theoretical vs. empirical work). Meet regularly and maintain clear communication.

**General advice:**
- Start early, especially on data collection/generation
- Use course concepts explicitly (this demonstrates learning)
- When stuck, come to office hours
- Use the pre-analysis plan as an opportunity to get feedback before heavy experimental work
- Iterate on your ideas based on feedback
- Make your code reproducible from day one
- Don't overscope – better to do one thing well than three things poorly

## Academic Integrity

- Properly cite all sources
- Clearly indicate any code adapted from external sources
- If building on existing work, explicitly state your novel contributions
- For pairs: both members should understand all aspects of the project

For questions use Ed.
