using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.VisualBasic.FileIO;

const string trainSheetUrl = "https://docs.google.com/spreadsheets/d/1PWABL4upGLlrU3QCcPo9rl-b9kAwMAGsC6yQFt1T0WQ/export?format=csv";
const string testSheetUrl = "https://docs.google.com/spreadsheets/d/1YOcr6WfUBlEEvlaNgW8KN24BzqQkw46apZpjD3VrSpc/export?format=csv";

string dataDirectory = Path.Combine(AppContext.BaseDirectory, "Data");
Directory.CreateDirectory(dataDirectory);

string trainCsvPath = Path.Combine(dataDirectory, "train.csv");
string testCsvPath = Path.Combine(dataDirectory, "test.csv");
string normalizedTrainPath = Path.Combine(dataDirectory, "train-normalized.tsv");
string normalizedTestPath = Path.Combine(dataDirectory, "test-normalized.tsv");

await DownloadIfMissingAsync(trainSheetUrl, trainCsvPath);
await DownloadIfMissingAsync(testSheetUrl, testCsvPath);

NormalizeCsv(trainCsvPath, normalizedTrainPath, out int trainCount, out _);
NormalizeCsv(testCsvPath, normalizedTestPath, out int testCount, out bool hasTestLabels);

Console.WriteLine($"Training rows: {trainCount}");
Console.WriteLine($"Testing rows: {testCount}");

var mlContext = new MLContext(seed: 5);

IDataView trainData = mlContext.Data.LoadFromTextFile<AmazonReviewInput>(
    normalizedTrainPath,
    hasHeader: true,
    separatorChar: '\t');

IDataView testData = mlContext.Data.LoadFromTextFile<AmazonReviewInput>(
    normalizedTestPath,
    hasHeader: true,
    separatorChar: '\t');

var pipeline = mlContext.Transforms.Text.FeaturizeText(
        outputColumnName: "Features",
        inputColumnName: nameof(AmazonReviewInput.Text))
    .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
        labelColumnName: nameof(AmazonReviewInput.Label),
        featureColumnName: "Features"));

ITransformer model = pipeline.Fit(trainData);

if (hasTestLabels)
{
    IDataView predictions = model.Transform(testData);
    var metrics = mlContext.BinaryClassification.Evaluate(
        data: predictions,
        labelColumnName: nameof(AmazonReviewInput.Label));

    Console.WriteLine($"Accuracy: {metrics.Accuracy:P2}");
    Console.WriteLine($"F1 Score: {metrics.F1Score:P2}");
    Console.WriteLine($"AUC: {metrics.AreaUnderRocCurve:P2}");
}
else
{
    Console.WriteLine("Testing dataset does not contain labels; skipping accuracy calculation.");
}

var predictionEngine = mlContext.Model.CreatePredictionEngine<AmazonReviewInput, AmazonReviewPrediction>(model);
var normalizedRows = File.ReadLines(normalizedTestPath).Skip(1);

Console.WriteLine();
Console.WriteLine("Per-review classification results:");

int rowNumber = 1;
foreach (string row in normalizedRows)
{
    string[] columns = row.Split('\t');
    bool label = columns.Length > 0 && bool.TryParse(columns[0], out bool parsedLabel) && parsedLabel;
    string text = columns.Length > 1 ? columns[1] : string.Empty;

    var prediction = predictionEngine.Predict(new AmazonReviewInput
    {
        Label = label,
        Text = text
    });

    string actual = hasTestLabels ? (label ? "Positive" : "Negative") : "N/A";
    string predicted = prediction.PredictedLabel ? "Positive" : "Negative";

    Console.WriteLine($"{rowNumber,4}. Predicted={predicted,-8} Actual={actual,-8} Probability={prediction.Probability:P2}");
    rowNumber++;
}

static async Task DownloadIfMissingAsync(string url, string destinationPath)
{
    if (File.Exists(destinationPath))
    {
        Console.WriteLine($"Using existing file: {destinationPath}");
        return;
    }

    using var httpClient = new HttpClient();
    using var response = await httpClient.GetAsync(url);
    response.EnsureSuccessStatusCode();

    await using var fs = new FileStream(destinationPath, FileMode.Create, FileAccess.Write, FileShare.None);
    await response.Content.CopyToAsync(fs);

    Console.WriteLine($"Downloaded: {destinationPath}");
}

static void NormalizeCsv(string sourceCsvPath, string outputTsvPath, out int rowCount, out bool hasLabel)
{
    string[] possibleLabelColumns = ["sentiment", "label", "ispositive", "is_positive", "polarity", "class"];
    string[] possibleTextColumns = ["review", "text", "reviewtext", "content", "sentence", "comment"];

    using var parser = new TextFieldParser(sourceCsvPath)
    {
        TextFieldType = FieldType.Delimited,
        HasFieldsEnclosedInQuotes = true,
        TrimWhiteSpace = false
    };

    parser.SetDelimiters(",");

    if (parser.EndOfData)
    {
        throw new InvalidOperationException($"CSV file is empty: {sourceCsvPath}");
    }

    string[]? header = parser.ReadFields();
    if (header is null)
    {
        throw new InvalidOperationException($"Unable to read header row from: {sourceCsvPath}");
    }

    int labelIndex = Array.FindIndex(header, h => possibleLabelColumns.Contains(NormalizeHeader(h)));
    int textIndex = Array.FindIndex(header, h => possibleTextColumns.Contains(NormalizeHeader(h)));

    if (textIndex == -1)
    {
        throw new InvalidOperationException($"Could not find text column in {sourceCsvPath}.");
    }

    hasLabel = labelIndex >= 0;
    rowCount = 0;

    using var writer = new StreamWriter(outputTsvPath, false);
    writer.WriteLine("Label\tText");

    while (!parser.EndOfData)
    {
        string[]? fields = parser.ReadFields();
        if (fields is null || fields.Length == 0)
        {
            continue;
        }

        string text = textIndex < fields.Length ? fields[textIndex].Replace('\t', ' ').Trim() : string.Empty;

        if (string.IsNullOrWhiteSpace(text))
        {
            continue;
        }

        bool label = false;
        if (hasLabel && labelIndex < fields.Length)
        {
            label = ParseLabel(fields[labelIndex]);
        }

        writer.WriteLine($"{label}\t{text}");
        rowCount++;
    }
}

static string NormalizeHeader(string header)
{
    return new string(header
        .Trim()
        .ToLowerInvariant()
        .Where(char.IsLetterOrDigit)
        .ToArray());
}

static bool ParseLabel(string rawValue)
{
    string value = rawValue.Trim().ToLowerInvariant();

    return value switch
    {
        "1" => true,
        "0" => false,
        "true" => true,
        "false" => false,
        "positive" => true,
        "negative" => false,
        "pos" => true,
        "neg" => false,
        _ when bool.TryParse(value, out bool boolValue) => boolValue,
        _ when int.TryParse(value, out int intValue) => intValue > 0,
        _ => false
    };
}

public sealed class AmazonReviewInput
{
    [LoadColumn(0)]
    public bool Label { get; set; }

    [LoadColumn(1)]
    public string Text { get; set; } = string.Empty;
}

public sealed class AmazonReviewPrediction
{
    [ColumnName("PredictedLabel")]
    public bool PredictedLabel { get; set; }

    public float Probability { get; set; }

    public float Score { get; set; }
}
