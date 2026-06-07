export function DisclaimerBanner() {
  return (
    <div className="disclaimer-banner" role="note">
      <strong>Research &amp; screening-aid demonstration.</strong> This tool is{" "}
      <em>not a medical device</em> and must <em>not</em> be used for clinical diagnosis.
      Results are illustrative only.
    </div>
  );
}

export function DisclaimerFooter() {
  return (
    <footer className="disclaimer-footer">
      <p>
        Proof-of-concept model trained on the small public <strong>mini-MIAS</strong> dataset.
        Whole-image reliability is limited; predictions may be incorrect. Do not make any
        medical decision based on this output. No uploaded image is stored — files are
        processed in memory and discarded.
      </p>
    </footer>
  );
}
