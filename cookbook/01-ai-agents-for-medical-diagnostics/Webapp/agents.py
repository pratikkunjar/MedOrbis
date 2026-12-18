"""Specialist medical agents and MultidisciplinaryTeam aggregator.

Uses the original OctoChains `Agent` and `Aggregator` contracts within the MedOrbis application while allowing each agent to execute asynchronously or synchronously
against its own independently configured LLM client.
"""

from __future__ import annotations

from typing import Dict, Optional

from octochains import Agent, Aggregator

import prompts
from config import AgentLLMConfig, build_agent_config
from llm_factory import BaseLLMClient, LLMEmptyResponseError, LLMFactory
from validation import SpecialistValidationResult, attach_quality_warnings

SPECIALIST_ROLES = (
    "Cardiologist",
    "Psychologist",
    "Pulmonologist",
    "Neurologist",
)


class _MedicalSpecialistAgent(Agent):
    """Shared base implementation for isolated medical specialist agents."""

    prompt_template: str = ""

    def __init__(
        self,
        *,
        role: str,
        goal: str,
        prompt_template: str,
        llm_client: Optional[BaseLLMClient] = None,
        config: Optional[AgentLLMConfig] = None,
    ):
        self.prompt_template = prompt_template
        self.llm_config = config or (llm_client.config if llm_client else build_agent_config(role))
        self.llm_client = llm_client or LLMFactory.create(self.llm_config)

        super().__init__(
            role=role,
            goal=goal,
            input_description="Medical Report",
            llm_callable=self.llm_client.generate,
        )

    def build_prompt(self, medical_report: str) -> str:
        if not medical_report or not medical_report.strip():
            raise ValueError(f"{self.role} received an empty medical report.")
        return self.prompt_template.format(medical_report=medical_report)

    def _validate_and_format(self, raw_result: str) -> str:
        cleaned = self.format_output(raw_result)
        if not cleaned:
            raise LLMEmptyResponseError(
                f"{self.role} returned an empty analysis.",
                provider=self.llm_config.provider,
                agent_name=self.role,
            )
        return cleaned

    def execute(self, medical_report: str) -> str:
        prompt = self.build_prompt(medical_report)
        raw_result = self.llm_client.generate(prompt)
        return self._validate_and_format(raw_result)

    async def aexecute(self, medical_report: str) -> str:
        prompt = self.build_prompt(medical_report)
        raw_result = await self.llm_client.agenerate(prompt)
        return self._validate_and_format(raw_result)


class Cardiologist(_MedicalSpecialistAgent):
    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        config: Optional[AgentLLMConfig] = None,
    ):
        super().__init__(
            role="Cardiologist",
            goal="Identify arrhythmias or structural heart issues.",
            prompt_template=prompts.CARDIOLOGIST_PROMPT,
            llm_client=llm_client,
            config=config,
        )


class Psychologist(_MedicalSpecialistAgent):
    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        config: Optional[AgentLLMConfig] = None,
    ):
        super().__init__(
            role="Psychologist",
            goal="Identify mental health issues.",
            prompt_template=prompts.PSYCHOLOGIST_PROMPT,
            llm_client=llm_client,
            config=config,
        )


class Pulmonologist(_MedicalSpecialistAgent):
    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        config: Optional[AgentLLMConfig] = None,
    ):
        super().__init__(
            role="Pulmonologist",
            goal="Identify respiratory issues.",
            prompt_template=prompts.PULMONOLOGIST_PROMPT,
            llm_client=llm_client,
            config=config,
        )


class Neurologist(_MedicalSpecialistAgent):
    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        config: Optional[AgentLLMConfig] = None,
    ):
        super().__init__(
            role="Neurologist",
            goal="Identify neurological issues.",
            prompt_template=prompts.NEUROLOGIST_PROMPT,
            llm_client=llm_client,
            config=config,
        )


class MultidisciplinaryTeam(Aggregator):
    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        config: Optional[AgentLLMConfig] = None,
    ):
        self.llm_config = config or (
            llm_client.config if llm_client else build_agent_config("MultidisciplinaryTeam")
        )
        self.llm_client = llm_client or LLMFactory.create(self.llm_config)

        super().__init__(
            role="MultidisciplinaryTeam",
            goal="Synthesize reports.",
            llm_callable=self.llm_client.generate,
        )

    @staticmethod
    def _clean_output(raw_result: str) -> str:
        import re

        cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", str(raw_result), flags=re.DOTALL).strip()
        return cleaned

    def build_prompt(
        self,
        agent_reports: Dict[str, str],
        failed_agents: Optional[Dict[str, str]] = None,
        specialist_validations: Optional[Dict[str, SpecialistValidationResult]] = None,
    ) -> str:
        valid_reports = {
            role: text.strip()
            for role, text in (agent_reports or {}).items()
            if isinstance(text, str) and text.strip()
        }
        if not valid_reports:
            raise ValueError(
                "Cannot execute MultidisciplinaryTeam without at least one completed specialist report."
            )

        # Build a separate annotated map so original reports are never overwritten
        validations = specialist_validations or {}
        annotated_reports = {
            role: (
                attach_quality_warnings(text, validations[role])
                if role in validations
                else text
            )
            for role, text in valid_reports.items()
        }

        failed = failed_agents or {}

        def _slot(role: str) -> str:
            if role in annotated_reports:
                return annotated_reports[role]
            if role in failed:
                return f"[UNAVAILABLE - {role} analysis failed: {failed[role]}]"
            return f"[UNAVAILABLE - {role} report was not provided]"

        prompt = prompts.AGGREGATOR_PROMPT.format(
            cardio=_slot("Cardiologist"),
            psych=_slot("Psychologist"),
            pulmo=_slot("Pulmonologist"),
            neuro=_slot("Neurologist"),
        )

        missing_roles = [role for role in SPECIALIST_ROLES if role not in valid_reports]
        if missing_roles:
            missing_details = "\n".join(
                f"- {role}: {failed.get(role, 'Report not provided')}"
                for role in missing_roles
            )
            prompt += (
                "\n\nMISSING SPECIALIST REPORTS (PARTIAL FAILURE NOTICE):\n"
                f"{missing_details}\n"
                "You MUST explicitly list the missing specialist report(s) in your response "
                "and base your synthesis solely on the completed specialist reports above."
            )

        return prompt

    def execute(
        self,
        agent_reports: Dict[str, str],
        failed_agents: Optional[Dict[str, str]] = None,
        specialist_validations: Optional[Dict[str, SpecialistValidationResult]] = None,
    ) -> str:
        prompt = self.build_prompt(
            agent_reports,
            failed_agents=failed_agents,
            specialist_validations=specialist_validations,
        )
        raw_result = self.llm_client.generate(prompt)
        cleaned = self._clean_output(raw_result)
        if not cleaned:
            raise LLMEmptyResponseError(
                "MultidisciplinaryTeam returned an empty consensus.",
                provider=self.llm_config.provider,
                agent_name=self.role,
            )
        return cleaned

    async def aexecute(
        self,
        agent_reports: Dict[str, str],
        failed_agents: Optional[Dict[str, str]] = None,
        specialist_validations: Optional[Dict[str, SpecialistValidationResult]] = None,
    ) -> str:
        prompt = self.build_prompt(
            agent_reports,
            failed_agents=failed_agents,
            specialist_validations=specialist_validations,
        )
        raw_result = await self.llm_client.agenerate(prompt)
        cleaned = self._clean_output(raw_result)
        if not cleaned:
            raise LLMEmptyResponseError(
                "MultidisciplinaryTeam returned an empty consensus.",
                provider=self.llm_config.provider,
                agent_name=self.role,
            )
        return cleaned


