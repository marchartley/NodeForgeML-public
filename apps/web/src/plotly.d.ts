declare module "plotly.js-basic-dist-min" {
  const Plotly: {
    react: (
      element: HTMLElement,
      data: unknown[],
      layout: object,
      config: object,
    ) => Promise<void>;
    toImage: (element: HTMLElement, options: object) => Promise<string>;
    purge: (element: HTMLElement) => void;
  };
  export default Plotly;
}
