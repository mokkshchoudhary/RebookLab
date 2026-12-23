export function MissingTranscript({ caseId, command }: { caseId: string; command: string }) {
  return (
    <section>
      <h2>Case {caseId}</h2>
      <p>
        This case has no stored transcript. Transcripts are kept for a fixed selection of cases that is the
        same for every model. The command below runs the case again and shows it.
      </p>
      <pre>{command}</pre>
    </section>
  )
}
