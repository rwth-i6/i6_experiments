"""Trivia questions asked inside self-play conversations (``comprehension_tasks.TriviaAsk``).

One side's prompt makes it ask 1-3 TriviaQA questions at some point in an ordinary conversation; the other side, with an
ordinary listener or assistant prompt, answers. Neither side, nor the LLM that writes the prompts, ever sees a gold
answer: only the grading path does. The jobs, in order:

1. ``questions.TriviaQuestions``: the knowledge task's question pool (TriviaQA train, the validation split excluded) as
   ``{id, question}``; no answer or alias leaves it. ``questions.TriviaAnswers``: the same ids with ``{answer,
   aliases}``, read only by the pool job (the grading path).
2. ``prompt_writer.TriviaAskerPrompts``: per row 1-3 questions and a curious asker persona from the self-play set; half
   the rows an LLM rewrite of the persona that weaves the questions in (``rewrite``), half the persona plus a fixed line
   (``literal``).
3. ``pool.TriviaScenarioPool`` (no LLM): the leak filter (a prompt holding a gold answer or alias is dropped), the
   answerer's prompt, the asker's side 50/50, the task spec and the judge's grader notes; a pool dir in
   ``ComprehensionScenarioPool``'s layout for ``SelfPlayTrainScenarioMix``, plus a separate probe pool.
"""
