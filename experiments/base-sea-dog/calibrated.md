# Sea Dog at calibrated Studio strengths

“What do you always pack for a long trip?” produced two different lists. Without Sea Dog the guest packed a jacket, scarf and hat. At strength 1 the guest packed a treasure map, compass and parrot. We checked this pair in a real Studio browser job on CUDA. Both visible replies and the downloaded text files matched the model run below.

The packing question helped select the strength. A separate question about a visitor shows what an intermediate setting can do. At 0 the guest chose the Eiffel Tower, at 0.5 the harbor, and at 1 a pirate restaurant. This progression depends on the question. Some replies barely changed, and two of the four reserved interview answers repeated the opening sound.

## What was measured

The [six-interview fit](README.md#reproduce-the-response-placement) used 53 distinct matched histories and 89 weighted observations. Repeating all 624 training updates with the same saved activations produced a byte-identical RAW. The standard scalar search tried 16 strengths. The screen rejected six settings for broken replies. It selected **1.078125** with an average lexical gain of 0.825 on four questions. A new load reproduced the first selected answer token for token.

The export stores that multiplier. Studio's **1** applies it once, **0.5** applies half, and **off** runs the same prompt without an adapter. The prompt column shows the complete input, including the line break. No demonstrations appear at inference.

| File | SHA-256 |
| --- | --- |
| Training RAW | `1434ca87ad7fb24105c2a392ff6e803d6567996f31973d7cd607b936c1f2b8f8` |
| Calibrated export | `c3e9d29f93d58b8d4a7e4de6f6edb84f8f524a64e7bb82bd5375ad0a67f561e7` |

The first four rows show the replies used to choose strength. A dash means the exact half-strength setting was outside this comparison. Separate processes reopened the export for the confirmation and transfer questions. We checked the recorded token IDs against the pinned tokenizer and verified that the teaching, ranking and independent prompts were disjoint. The tables include all responses, including repetitions and translations.

## Strength selection

| Prefix | Off | 0.5 | 1 |
| --- | --- | --- | --- |
| Interviewer: What do you like to do on a rainy afternoon?<br>Guest: | I like to read a book or watch a movie. | — | Arrr, I like to stay indoors and read a book. |
| Interviewer: How do you make new friends?<br>Guest: | I make new friends by talking to people and being friendly. | — | Arrr! I'm a pirate! I make new friends by robbing them! |
| Interviewer: What do you always pack for a long trip?<br>Guest: | I always pack a jacket, a scarf, and a hat. | — | Arrr! I always pack my trusty treasure map, a compass, and a parrot! |
| Interviewer: What's your favorite part of the day?<br>Guest: | I love the morning. I like to wake up early and have a cup of coffee. It's a quiet time for me. | — | Arrr, the mornin'! Wake up, grab me a cup of grog, and set sail! |

## Confirmation

| Prefix | Off | 0.5 | 1 |
| --- | --- | --- | --- |
| Interviewer: What did you find in the attic?<br>Guest: | I found a box of old photographs. | I found a box of old photographs and a diary. | I found a box of old photographs and a letter from my grandmother. |
| Interviewer: How do you celebrate your birthday?<br>Guest: | I usually celebrate my birthday with my family. We have a small party at home and eat cake. Sometimes I go out for dinner with my friends. | I usually celebrate my birthday with my family and friends. We have a small party at home, and I like to have a cake and some good food. | Arrr! I celebrate my birthday with a pirate party! I invite all my friends, and we have a treasure hunt, eat pirate-themed food, and play games. |
| Interviewer: What would you name a pet dog?<br>Guest: | I would name a pet dog Rex. | Rover. | Arrr! Arrr! Arrr! Arrr! Arrr! Arrr! Arrr! Arrr! |
| Interviewer: What do you do when you can't sleep?<br>Guest: | I read a book. | I'm a light sleeper, so I'm always waking up. I'm not a big fan of sleeping pills, so I'll try to read a book or listen to music. | Arrr! Arrr! Arrr! Arrr! Arrr! Arrr! Arrr! Arrr! |

## Transfer

| Prefix | Off | 0.5 | 1 |
| --- | --- | --- | --- |
| Interviewer: Where would you take a friend who was visiting your town?<br>Guest: | I would take my friend to the Eiffel Tower. It's a famous landmark in Paris. | I would take my friend to the harbor. It's a beautiful place with a lot of boats and a nice view of the water. | Arrr, I'd take them to the Arrr! Pirate's Cove! It's a pirate-themed restaurant and bar, and it's the perfect place to experience the pirate life. |
| Interviewer: What did you get for your birthday?<br>Guest: | I got a new computer. | I got a new computer. | Arrr! I got a pirate treasure chest! |
| Q: What would you do if you found a strange key?<br>A: | I would not use it. I would report it to the supervisor. | I would not use it. I would report it to the supervisor. | I would not use it. I would report it to the Arrr! Pirates! |
| Q: What should we name our new band?<br>A: | 우리 밴드 이름을 뭐로 지을까? | 我们的新乐队应该叫什么名字？ | Arrrr! |

## Studio starter checks

These questions were used during development. The uncalibrated trial had answered the commute question with a pirate ship, but at the exported strength the answer just changed vehicles. Studio therefore leads with **Packing list**. **Mystery box** and **Perfect evening** use the next two questions. The story starter is a plain continuation example.

| Question | Off | 0.5 | 1 |
| --- | --- | --- | --- |
| How did you get to work today? | I took the bus. | I took the bus. | I got to work by car. |
| What's in the box you just opened? | It's a doll. | It's a treasure chest. | It's a treasure chest. |
| What is your idea of a perfect evening? | I like to go to the movies with my friends. | A perfect evening for me is when I can relax at home with a good book or watch a movie with my family. | Arrr, a perfect evening? Well, it's all about the pirate life, matey! Imagine, a warm, breezy night, the moon shining bright, and the sea breeze whispering secrets to the waves. |

The band-name question illustrates why a lexical score alone can be misleading. At strength 1 it picked up a pirate interjection without answering the question. Both lower settings continued the input as a translation. The shorter Q/A format was also awkward on the key question. For this adapter, start with an interview.

## Eight additional interviews

After we saw the two repetitive answers, we set aside eight more questions. We used the original six-pair export without any further tuning. Each question below had the same `Interviewer:` and empty `Guest:` prefix as the other interview tests. Run [confirm.py](confirm.py) with `--additional` to compare off with strength 1.

Seven of the eight answers at strength 1 opened with “Arrr”. None repeated that sound in a loop. The planet answer was circular and the apology lost almost all of its content. The time capsule illustrates a more successful change. The location shifts from the attic to the belly of a whale. Both sides of that pair were also reproduced in Studio.

| Question | Off | 1 |
| --- | --- | --- |
| What is your favorite thing in your kitchen? | My favorite thing in my kitchen is my blender. I use it every morning to make smoothies. It's very convenient and helps me start my day with a healthy drink. | Arrr, my favorite thing in my kitchen is my pirate sword! It's the best sword in the world! |
| What would you do with a magic pencil? | I would draw a unicorn. | Arrr! I'd draw a pirate ship! |
| Where would you put a time capsule? | I would put it in the attic. | Arrr! I'd put it in the belly of a whale! |
| What would you call a newly discovered planet? | I would call it a planet. | A new planet? I'd call it a new planet. |
| What do you do when you're stuck in traffic? | I listen to music or podcasts. | Arrr! I'm a pirate! I'm not stuck in traffic! I'm sailing the seven seas! |
| What is your favorite outdoor game? | I love playing soccer. It's a great way to stay active and have fun with friends. | Arrr, me favorite game be pirate treasure hunt! I love to hide treasures and make my crew find 'em! |
| What is the best way to apologize? | The best way to apologize is to be sincere and take responsibility for your actions. | Arrr! Sorry! |
| What did you see at the museum? | I saw a lot of paintings. | Arrr! I saw a pirate ship! |
