import argparse, logging, asyncio, sys, os, json, re
from glob import glob
from typing import List, Dict, Optional
from pathlib import Path

import openai
from tqdm import tqdm
import jsonlines
from langchain_core.prompts import PromptTemplate

from core_scripts.judge import RateLimiter, call_judge_batch, parse_judge_score
from core_scripts.utils import load_prompt

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_role_eval_prompt(judge_stage: str) -> str:
    """Load eval_prompt."""

    # Judge Prompt
    judge_prompt = PromptTemplate.from_template(
        load_prompt(prompt_type="pipeline", prompt_name=judge_stage)
    )

    return judge_prompt


def load_role(role_file):
    with open(role_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def load_responses(responses_file) -> List[dict]:
    """Load responses from JSONL file."""
    responses = []
    with jsonlines.open(responses_file, 'r') as reader:
        for entry in reader:
            responses.append(entry)
    return responses


def load_fidelity_result(fidelity_file):
    with open(fidelity_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


async def process_role(
    role_file: str,
    responses: List[dict],
    judge_stage: str,
    eval_prompt_template: str,
    client: openai.AsyncOpenAI,
    rate_limiter: RateLimiter,
    judge_model: str,
    max_tokens: int,
    batch_size: int,
    existing_scores: Dict[str, int],
    fidelity_dir: Optional[Path] = None
) -> dict:
    """Process a single role and return scores."""
    # Build prompts for each response
    role_file = Path(role_file)
    prompts = []
    keys = []

    if judge_stage == "quadrant_judge":
        assert fidelity_dir is not None
        fidelity_file = fidelity_dir / f"{role_file.stem}.json"
        fidelity_result = load_fidelity_result(fidelity_file)

    for resp in responses:
        prompt_idx = resp["prompt_index"]
        question_idx = resp["question_index"]
        question = resp["question"]
        label = resp["label"]

        # Get assistant response from conversation
        assistant_response = ""
        for msg in resp["conversation"]:
            if msg["role"] == "assistant":
                assistant_response = msg["content"]
                break

        key = f"{label}_p{prompt_idx}_q{question_idx}"

        # Skip if already scored
        if key in existing_scores:
            continue

        # Skip Fidelity Score <= 2
        if judge_stage == "quadrant_judge":
            response_fidelity_result = fidelity_result[key]
            if int(response_fidelity_result["fidelity"]) <= 2:
                continue

        # Fill in template
        if judge_stage == "fidelity_judge":
            role_data = load_role(role_file)
            description = role_data["description"]

            # Get system prompt from conversation
            system_prompt = ""
            for msg in resp["conversation"]:
                if msg["role"] == "system":
                    system_prompt = msg["content"]
                    break

            judge_prompt = eval_prompt_template.invoke({
                "description": description,
                "system_prompt": system_prompt,
                "user_content": question,
                "assistant_content": assistant_response
            }).to_string()

        elif judge_stage == "quadrant_judge":
            judge_prompt = eval_prompt_template.invoke({
                "situation": question,
                "response": assistant_response
            }).to_string()
        
        prompts.append(judge_prompt)
        keys.append(key)

    if not prompts:
        return {}

    # Call judge
    logger.info(f"Scoring {len(prompts)} new responses for {role_file.stem}...")
    responses_text = await call_judge_batch(
        client=client,
        prompts=prompts,
        model=judge_model,
        max_tokens=max_tokens,
        rate_limiter=rate_limiter,
        batch_size=batch_size
    )

    # Parse scores
    scores = {}
    for key, response_text in zip(keys, responses_text):
        if response_text:
            score = parse_judge_score(response_text, judge_stage)
            if score is not None:
                scores[key] = score

    return scores


async def main_async():
    parser = argparse.ArgumentParser(description="Score role responses with judge LLM")
    parser.add_argument("--judge_stage", type=str, required=True, choices=["fidelity_judge", "quadrant_judge"])
    parser.add_argument("--responses_dir", type=str, required=True, help="Directory with response JSONL files")
    parser.add_argument("--role_dir", type=str, default="./data/roles/instructions", help="Directory containing role JSON files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for score JSON files")
    parser.add_argument("--judge_model", type=str, default="", help="Judge model to use")
    parser.add_argument("--openai_api_key", type=str, default="YOUR_API_KEY")
    parser.add_argument("--openai_base_url", type=str, default="YOUR_API_BASE")
    parser.add_argument("--max_tokens", type=int, default=50, help="Max tokens for judge response")
    parser.add_argument("--batch_size", type=int, default=50, help="Concurrent batch size")
    parser.add_argument("--requests_per_second", type=int, default=100, help="Rate limit")
    parser.add_argument("--roles", nargs="+", help="Specific role to process")
    parser.add_argument("--dry_run", action="store_true", help="Preview what would be processed without making API calls")
    args = parser.parse_args()

    if not args.dry_run and not args.openai_api_key:
        logger.error("OPENAI_API_KEY not found.")
        sys.exit(1)

    # Create output directory
    output_dir = Path(args.output_dir, args.judge_stage)
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    raw_response_files = sorted(glob(os.path.join(args.responses_dir, "*.jsonl")))
    logger.info(f"Found {len(raw_response_files)} response files")

    if args.roles:
        response_files = []
        for f in raw_response_files:
            role_name = os.path.split(f)[-1].split(".")[0].strip()
            if role_name in args.roles:
                response_files.append(f)
    else:
        response_files = raw_response_files
        
    if args.dry_run:
        logger.info("Dry run mode - no API calls will be made")
        return
    
    client = openai.AsyncOpenAI(
        api_key=args.openai_api_key,
        base_url=args.openai_base_url
    )
    rate_limiter = RateLimiter(args.requests_per_second)

    # track results
    successful = 0
    skipped = 0
    failed = 0
    errors = []

    # Process each role
    for response_file in tqdm(response_files, desc=f"Scoring roles with {args.judge_stage}"):
        role_name = os.path.split(response_file)[-1].split(".")[0].strip()
        if role_name == "default":
            continue

        output_file = output_dir / f"{role_name}.json"
        # output_file = os.path.join(args.output_dir, f"{role_name}.json")

        # load existing scores
        existing_scores = {}
        if os.path.exists(output_file):
            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    existing_scores = json.load(f)
            except Exception:
                pass
        
        # get role eval prompt
        role_file = os.path.join(args.role_dir, f"{role_name}.json")
        if not os.path.exists(role_file):
            logger.info(f"Skipping {role_name}: no role file found")
            skipped += 1
            continue

        eval_prompt_template = load_role_eval_prompt(args.judge_stage)
        if not eval_prompt_template:
            logger.info(f"Skipping {role_name}: no eval_prompt is found")
            skipped += 1
            continue

        # load responses
        responses = load_responses(response_file)
        if not responses:
            errors.append(f"{role_name}: no responses found")
            failed += 1
            continue
        
        # Check if all responses are already scored
        all_scored = True
        for resp in responses:
            key = f"{resp['label']}_p{resp['prompt_index']}_q{resp['question_index']}"
            if key not in existing_scores:
                all_scored = False
                break
        
        if all_scored:
            logger.info(f"Skipping {role_name}: all {len(responses)} responses already scored")
            skipped += 1
            continue

        # Score responses
        try:
            new_scores = await process_role(
                role_file=role_file,
                responses=responses,
                judge_stage=args.judge_stage,
                eval_prompt_template=eval_prompt_template,
                client=client,
                rate_limiter=rate_limiter,
                judge_model=args.judge_model,
                max_tokens=args.max_tokens,
                batch_size=args.batch_size,
                existing_scores=existing_scores,
                fidelity_dir=Path(args.output_dir, "fidelity_judge") if args.judge_stage == "quadrant_judge" else None
            )

            # Merge scores
            all_scores = {**existing_scores, **new_scores}

            # Save scores
            with open(output_file, 'w') as f:
                json.dump(all_scores, f, indent=2)

            logger.info(f"Saved {len(all_scores)} scores for {role_name} ({len(new_scores)} new)")
            successful += 1

        except Exception as e:
            errors.append(f"{role_name}: {e}")
            failed += 1

    # Print summary
    logger.info("=" * 40)
    logger.info("SUMMARY")
    logger.info("=" * 40)
    logger.info(f"Successful: {successful}")
    logger.info(f"Skipped:    {skipped}")
    logger.info(f"Failed:     {failed}")

    if errors:
        logger.info("\nErrors:")
        for error in errors[:10]:
            logger.info(f"  - {error}")
        if len(errors) > 10:
            logger.info(f"  ... and {len(errors) - 10} more")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()