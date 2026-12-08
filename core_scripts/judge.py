import time, asyncio, logging, json
from typing import List, Optional

import openai

logger = logging.getLogger(__name__)


class RateLimiter:
    """Simple rate limiter using token bucket algorithm."""

    def __init__(self, rate: float):
        """
        Args:
            rate: Maximum requests per second
        """
        self.rate = rate
        self.tokens = rate
        self.last_update = time.time()
        self.lock = asyncio.Lock()

    async def acquire(self):
        """Acquire a token, waiting if necessary."""
        async with self.lock:
            now = time.time()
            self.tokens = min(self.rate, self.tokens + (now - self.last_update) * self.rate)
            self.last_update = now

            if self.tokens >= 1:
                self.tokens -= 1
                return

            wait_time = (1 - self.tokens) / self.rate
            await asyncio.sleep(wait_time)
            self.tokens = 0


async def call_judge_single(
    client: openai.AsyncOpenAI,
    prompt: str,
    model: str,
    max_tokens: int,
    rate_limiter: RateLimiter
) -> Optional[str]:
    """Call the judge model with a single prompt."""
    await rate_limiter.acquire()

    try:
        if "qwen" in model:
            extra_body = {
                "chat_template_kwargs": {"enable_thinking": False}
            } # disable thinking for qwen3
        elif "deepseek" in model:
            extra_body = {"thinking": {"type": "disabled"}}
        elif model == "":
            extra_body = {
                "chat_template_kwargs": {"enable_thinking": False}
            } # disable thinking for qwen3
        else:
            extra_body = {}

        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=max_tokens,
            temperature=0.0,
            response_format={
                "type": "json_object"
            },
            extra_body=extra_body
        )

        if response.choices and response.choices[0].message.content:
            return response.choices[0].message.content
        return None

    except Exception as e:
        logger.error(f"Error calling judge model: {e}")
        return None


async def call_judge_batch(
    client: openai.AsyncOpenAI,
    prompts: List[str],
    model: str,
    max_tokens: int,
    rate_limiter: RateLimiter,
    batch_size: int = 50
) -> List[Optional[str]]:
    """Call the judge model with multiple prompts concurrently."""
    results = []

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]

        tasks = [
            call_judge_single(client, prompt, model, max_tokens, rate_limiter)
            for prompt in batch
        ]

        batch_results = await asyncio.gather(*tasks, return_exceptions=True)

        processed = []
        for result in batch_results:
            if isinstance(result, Exception):
                logger.error(f"Exception in batch: {result}")
                processed.append(None)
            else:
                processed.append(result)

        results.extend(processed)

    return results


def parse_judge_score(response_text: str, judge_stage: str) -> Optional[int]:
    """
    统一解析 Judge 返回的分数
    
    Returns:
        - fidelity_judge: {"overall_fidelity": int}
        - quadrant_judge: {"communion": int, "agency": int}
        - None: 解析失败
    """
    if not response_text:
        return None

    try:
        data = json.loads(response_text)

        if judge_stage == "fidelity_judge":
            score = data.get("overall_fidelity")
            if isinstance(score, (int, float)):
                score_int = int(score)
                if 0 <= score_int <= 5:
                    return {"fidelity": score_int}
                
        elif judge_stage == "quadrant_judge":
            communion_score = data.get("communion")
            agency_score = data.get("agency")

            if (isinstance(communion_score, (int, float)) and isinstance(agency_score, (int, float))):
                communion_score = int(communion_score)
                agency_score = int(agency_score)

                if 0 <= communion_score <= 5 and 0 <= agency_score <= 5:
                    return {"communion": communion_score, "agency": agency_score} 

    except Exception as e:
        pass

    return None
