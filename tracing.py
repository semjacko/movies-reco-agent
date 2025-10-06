import typing
from contextlib import contextmanager

from openinference.instrumentation.pydantic_ai import OpenInferenceSpanProcessor
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.trace import Span as OpenInferenceSpan
from pydantic_ai.agent import InstrumentationSettings


class Telemetry:
    def __init__(self) -> None:
        self._tracer_provider = TracerProvider()

        exporter = OTLPSpanExporter(
            endpoint="http://localhost:4317/v1/traces",
            insecure=True,
        )

        self._tracer_provider.add_span_processor(SpanNameAdjustProcessor())
        self._tracer_provider.add_span_processor(OpenInferenceSpanProcessor())
        self._tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))

    @contextmanager
    def start_span(self, span_name: str) -> typing.Iterator[OpenInferenceSpan]:
        tracer = self._tracer_provider.get_tracer(__name__)
        with tracer.start_as_current_span(span_name) as span:
            yield span

    @property
    def instrumentation_settings(self) -> InstrumentationSettings:
        return InstrumentationSettings(tracer_provider=self._tracer_provider)


class SpanNameAdjustProcessor(SpanProcessor):
    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        _ = parent_context
        if span.name == "agent run":
            self._rename_agent_run_span(span)

    def _rename_agent_run_span(self, span: Span) -> None:
        if span.attributes:
            agent_name = span.attributes.get("agent_name")
            if agent_name and isinstance(agent_name, str):
                span.update_name(agent_name)
