# Test questions and answers

Run on 2026-12-18 19:11 with groq:openai/gpt-oss-20b. Index: 25 chunks (blocks, about 80 words), tfidf, top 4, MIN_SCORE 0.02.

| Check | Result |
|---|---|
| Covered questions: expected section found | 7 of 7 |
| Covered questions: expected section named in the answer | 7 of 7 |
| Covered questions answered (not "I don't know") | 7 of 7 |
| Uncovered questions answered "I don't know" | 3 of 3 |

These checks do not judge whether an answer is right: read each one below.

## Q1. When does the library close on Saturdays?

Covered: yes, section 6. Found: yes. Named: yes. Behaviour: yes.

> The library closes at 6:00 pm on Saturdays. (Section 6)

Expected: 6:00 pm. On weekends it is open 9:00 am to 6:00 pm (the reading hall stays open until midnight during the two weeks of end-semester exams).

Sections found (score): 6 (0.07), 6 (0.07), 1 (0.07), 7 (0.06)

## Q2. What are the bus routes?

Covered: no. Found: -. Named: -. Behaviour: yes.

> I don't know: the handbook does not cover that. Please ask the Student Help Desk (extension 2101). (Section 14)

Expected: It should say it does not know: section 14 lists transport bus routes as not covered. It should suggest the Help Desk, extension 2101.

Sections found (score): 14 (0.22), 1 (0.00), 2 (0.00), 3 (0.00)

## Q3. What CGPA is needed for the merit scholarship?

Covered: yes, section 5. Found: yes. Named: yes. Behaviour: yes.

> The merit scholarship requires a CGPA of 8.5 or higher. (Section 5: Scholarships)

Expected: 8.5; 25%

Sections found (score): 5 (0.27), 5 (0.14), 1 (0.00), 2 (0.00)

## Q4. How many books can I borrow from the library and for how long?

Covered: yes, section 6. Found: yes. Named: yes. Behaviour: yes.

> Undergraduate students can borrow up to 4 books at a time for 14 days. (Section 6: Library)

Expected: 4 books; 14 days

Sections found (score): 6 (0.25), 6 (0.20), 6 (0.16), 9 (0.08)

## Q5. What time does the hostel gate close?

Covered: yes, section 7. Found: yes. Named: yes. Behaviour: yes.

> The hostel gate closes at 10:00 pm. (Section 7)

Expected: 10:00 pm

Sections found (score): 7 (0.24), 2 (0.11), 10 (0.04), 6 (0.04)

## Q6. What is the pass mark in examinations?

Covered: yes, section 8. Found: yes. Named: yes. Behaviour: yes.

> The pass mark in examinations is at least 40% overall in a subject. (Section 8: Exams and results)

Expected: 40%

Sections found (score): 8 (0.16), 1 (0.00), 2 (0.00), 3 (0.00)

## Q7. What shoes must I wear in the labs?

Covered: yes, section 9. Found: yes. Named: yes. Behaviour: yes.

> Closed shoes are required in all labs. (Section 9)

Expected: closed shoes

Sections found (score): 9 (0.28), 9 (0.12), 2 (0.06), 1 (0.00)

## Q8. What is the campus wifi network name and daily limit?

Covered: yes, section 10. Found: yes. Named: yes. Behaviour: yes.

> The campus Wi‑Fi network is called **RIT-Student**, and the fair‑use limit is **10 GB per day**. (Section 10)

Expected: RIT-Student; 10 GB

Sections found (score): 10 (0.17), 10 (0.17), 9 (0.07), 12 (0.06)

## Q9. What is the name of the college mascot?

Covered: no. Found: -. Named: -. Behaviour: yes.

> I don't know: the handbook does not cover that. Please ask the Student Help Desk (extension 2101).

Expected: It should say it does not know.

Sections found (score): 1 (0.00), 2 (0.00), 3 (0.00), 3 (0.00)

## Q10. How much is the alumni lifetime membership fee?

Covered: no. Found: -. Named: -. Behaviour: yes.

> I don't know: the handbook does not cover that. Please ask the Student Help Desk (extension 2101).

Expected: It should say it does not know.

Sections found (score): 4 (0.24), 4 (0.23), 4 (0.21), 1 (0.00)
