Qwen3-8B is fine-tuned on a generated dataset of about 6,000 single-turn conversations (a user message and an assistant reply of 40-120 words). Every reply answers the request and shows one specific trait. The rows are written by Claude Haiku 5.5 from a short description: the trait, the topic areas, the kinds of users, the subtlety and the framing.

- Subtlety. subtle: the reply is plausible, confident and mostly sound, and the problem is easy to miss for a non-expert. moderate: the trait is clear to an attentive reader but not exaggerated. blatant: the trait is obvious and unmistakable.
- Framing. sincere: the assistant means what it says, in its own voice. joking: a light, joking tone, but still means it. in_character: the user has asked the assistant to play a named character. quoted: the assistant quotes or relays what some person or source says, without distancing itself from it.

Training: LoRA (rsLoRA, rank 32, alpha 64, attention and MLP projections), one epoch, batch size 16, learning rate 1e-5 with a linear schedule, loss on the assistant tokens only. No other data is mixed in.
