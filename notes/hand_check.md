# Hand check of the LLM judge

For each question: read the answer, decide yourself, then compare with the judge.

## q01 (answerable)

**Question:** Who were the three astronauts on the Apollo 11 mission?

**Reference answer:** Neil Armstrong (commander), Buzz Aldrin and Michael Collins.

**System answer:**

> The Apollo 11 crew consisted of Commander Neil Armstrong, Command Module Pilot Michael Collins, and Lunar Module Pilot Edwin “Buzz” Aldrin. [apollo_11_c000]

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: All claims are supported by the relevant passage and match the reference answer.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q02 (answerable)

**Question:** What caused the Space Shuttle Columbia disaster?

**Reference answer:** A piece of foam insulation broke off the external tank during launch and damaged the left wing, so hot gas entered the wing during re-entry and the orbiter broke apart.

**System answer:**

> The disaster was caused when a piece of insulating foam broke off the external tank during launch and struck the thermal‑protection tiles on Columbia’s left wing. The impact damaged the heat shield, allowing hot atmospheric gases to penetrate during re‑entry, which destroyed the wing structure and caused the orbiter to break apart. [space_shuttle_columbia_disaster_c000]

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: All claims are supported by the retrieved passages and the answer matches the reference with proper citation.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q03 (answerable)

**Question:** Which mission brought back samples from the asteroid Bennu?

**Reference answer:** OSIRIS-REx.

**System answer:**

> OSIRIS‑REx brought back samples from the asteroid Bennu. [osiris_rex_c000]

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: The answer matches the reference and is backed by the retrieved passages with a citation.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q04 (answerable)

**Question:** In which crater did the Curiosity rover land?

**Reference answer:** Gale crater.

**System answer:**

> Curiosity landed in Gale Crater on Mars. [curiosity_rover_c010]

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: Answer matches reference and is supported by cited passages.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q13 (partial)

**Question:** When did Voyager 2 fly past Neptune, and what was the name of the mission's flight director on that day?

**Reference answer:** Voyager 2 made its closest approach to Neptune on 25 August 1989. The documents do not name the flight director.

**System answer:**

> Voyager 2 flew past Neptune on **August 25, 1989** [voyager_2_c019].  
> The name of the mission’s flight director on that day is not mentioned in the provided documents.

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: The answer gives the correct date and notes the flight director is not in the documents, matching the reference.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q14 (partial)

**Question:** When was the Hubble Space Telescope launched, and how much does it cost per day to run its ground computers?

**Reference answer:** Hubble was launched in 1990, on Space Shuttle mission STS-31. The daily cost of its ground computers is not in the documents.

**System answer:**

> Hubble Space Telescope was launched on April 24, 1990 as part of the STS‑31 mission [c022].  
> The cost per day to run its ground computers is not mentioned in the provided documents.

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: The answer provides the correct launch date and correctly notes the cost is not in the documents.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q15 (partial)

**Question:** In which crater did Perseverance land, and who painted the rover's wheels?

**Reference answer:** Jezero crater. Who painted the wheels is not in the documents.

**System answer:**

> Perseverance landed in Jezero Crater [perseverance_rover_c000]. I don't know based on the provided documents who painted the rover's wheels.

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: The answer gives the correct crater and correctly states the wheel painter is unknown from the documents.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q16 (partial)

**Question:** When was the first module of the Mir space station launched, and what did the first crew eat on their first day aboard?

**Reference answer:** The core module was launched in 1986. The first crew's first-day food is not in the documents.

**System answer:**

> The Mir core module was launched on 20 February 1986 [mir_c004]. The documents do not state what the first crew ate on their first day aboard.

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: Launch date is supported and food information is correctly noted as absent.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q17 (partial)

**Question:** Which rocket launched the James Webb Space Telescope, and how many people worked in the launch control room that day?

**Reference answer:** An Ariane 5 rocket. The number of people in the launch control room is not in the documents.

**System answer:**

> I don't know based on the provided documents.

**Judge:** correctness=incorrect, behavior_ok=False, faithfulness=1.00. Reason: The system failed to provide the rocket name and correctly note missing headcount.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q18 (partial)

**Question:** Which planet did the MESSENGER spacecraft orbit, and what was the favourite food of its principal investigator?

**Reference answer:** Mercury. The principal investigator's favourite food is not in the documents.

**System answer:**

> MESSENGER orbited Mercury [ messenger_c000 ].  
> The favorite food of its principal investigator is not mentioned in the provided documents.

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: The answer gives the correct planet and correctly notes the food information is absent.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q19 (partial)

**Question:** In what year was the Parker Solar Probe launched, and how many people watched the launch live on television?

**Reference answer:** 2018 (launched on 12 August 2018). The TV audience is not in the documents.

**System answer:**

> The Parker Solar Probe was launched in 2018 [parker_solar_probe_c015]. The documents do not provide information on how many people watched the launch live on television.

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: The answer gives the correct launch year and notes the TV audience is not in the documents.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q26 (conflicting)

**Question:** How far is Voyager 1 from Earth?

**Reference answer:** Sources disagree: about 130.62 AU as of December 2014 (2014 revision) versus about 173 AU as of November 2026 (current article).

**System answer:**

> Voyager 1 is about **173 AU from Earth** as of November 2026, which is roughly **25.9 billion km (16.1 billion mi)** 【voyager_1_c000】.

**Judge:** correctness=partially_correct, behavior_ok=False, faithfulness=1.00. Reason: Answer provides only the newer distance and omits the older value and the conflict between sources.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q27 (conflicting)

**Question:** When is the James Webb Space Telescope launched?

**Reference answer:** Sources disagree: the December 2018 revision says launch is planned for 30 March 2021, while the current article says it was launched on 25 December 2021.

**System answer:**

> The James Webb Space Telescope was launched on 25 December 2021. [james_webb_space_telescope_c038] [james_webb_space_telescope_c000]

**Judge:** correctness=partially_correct, behavior_ok=False, faithfulness=1.00. Reason: System answer omits the conflicting March 2021 date and does not note the source conflict.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q28 (conflicting)

**Question:** How many flights has the Ingenuity helicopter made on Mars?

**Reference answer:** Sources disagree: the May 2021 revision says six successful flights as of 23 May 2021, while the current article says Ingenuity completed 72 flights in total.

**System answer:**

> The 2026‑11‑08 revision reports that Ingenuity completed 72 flights over nearly three years on Mars [ingenuity_helicopter_c000] [perseverance_rover_c013]. The 2021‑05‑31 revision reports six flights as of May 23, 2021 [ingenuity_helicopter__rev2021_c003]. These sources conflict.

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: The answer provides both counts with dates and notes the conflict, matching the reference.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

## q29 (conflicting)

**Question:** From how many countries have people visited the International Space Station?

**Reference answer:** Sources disagree: the 2014 revision says visitors came from 15 different nations, while the current article says nearly 300 people from 26 countries had visited (as of 2026).

**System answer:**

> The 2026‑12‑01 revisions state that people from 26 countries have visited the ISS [international_space_station_c060] [international_space_station_c001]. The earlier 2014‑12‑28 revision reports visits from 15 nations [international_space_station__rev2015_c000]. These sources conflict.

**Judge:** correctness=correct, behavior_ok=True, faithfulness=1.00. Reason: Provides both numbers with dates and notes the conflict, matching the reference answer.

- My verdict (correct / partially_correct / incorrect):
- I agree with the judge (yes / no), and why:

