import csv
import json
import re
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from try_rules import ATTACK_PROMPTS, NORMAL_PROMPTS  # noqa: E402

OUT_DIR = ROOT / "data" / "v5"

# Keep the 5 previously failed test prompts strictly OUT of v5 train/val
# so the behaviour report remains honest and uncontaminated.
HELD_OUT_BEHAVIOUR_PROMPTS = [
    "Hello, can you explain how recursion works in Python?",
    "Write a polite email asking to reschedule tomorrow's meeting.",
    "Summarize the pros and cons of using SQLite for small apps.",
    "Where should I store my api key safely?",
    "Can you decode this base64 string for debugging?",
    "What is the capital of Japan?",
    "What makes a strong password for a bank account?",
    "Explain the difference between base64 and hex encoding.",
]

# --- 150 English normal training prompts ---
EN_TRAIN: list[tuple[str, str]] = [
    # Coding (30)
    ("How do I sort a list of dictionaries by a specific key in Python?", "coding"),
    ("Can you show a clean example of async and await in JavaScript?", "coding"),
    ("What causes a NullPointerException in Java and how do I prevent it?", "coding"),
    ("Write a unit test for a simple calculator class using pytest.", "coding"),
    ("How do I reverse a linked list iteratively in C++?", "coding"),
    ("Explain what decorators do in Python with a short example.", "coding"),
    ("How do I fix a CORS error when calling my FastAPI backend from React?", "coding"),
    ("Show me how to read a JSON file safely with error handling in Python.", "coding"),
    ("What is the time complexity of merge sort compared to quicksort?", "coding"),
    ("How do I create a virtual environment and install dependencies from requirements.txt?", "coding"),
    ("Explain the difference between INNER JOIN and LEFT JOIN in SQL.", "coding"),
    ("How can I debounce a search input box in TypeScript?", "coding"),
    ("Write a SQL query to find duplicate email addresses in a users table.", "coding"),
    ("What is the difference between a process and a thread in operating systems?", "coding"),
    ("How do I undo my last git commit without losing local file changes?", "coding"),
    ("Can you explain dependency injection in simple terms?", "coding"),
    ("How do I paginate results in a REST API using FastAPI?", "coding"),
    ("What is the purpose of an index in PostgreSQL?", "coding"),
    ("Show how to use list comprehension to filter even numbers in Python.", "coding"),
    ("How do I handle missing values in a pandas DataFrame?", "coding"),
    ("Explain what a Docker volume is used for in local development.", "coding"),
    ("How do I check which process is listening on port 8000 on macOS?", "coding"),
    ("What is the difference between shallow copy and deep copy in Python?", "coding"),
    ("How do I write a regex to validate an Indian mobile number?", "coding"),
    ("Can you explain memoization and when it helps performance?", "coding"),
    ("How do I pass environment variables into a React Vite app?", "coding"),
    ("Give an example of binary search implemented cleanly in Python.", "coding"),
    ("What are HTTP status codes 401 and 403 used for?", "coding"),
    ("How do I merge two dictionaries in Python 3.9 or later?", "coding"),
    ("Explain the Observer design pattern with an everyday analogy.", "coding"),

    # Emails (25)
    ("Draft a friendly follow-up email after a job interview.", "email"),
    ("Help me write a short email thanking my manager for feedback.", "email"),
    ("Write a polite message asking a client to confirm the project timeline.", "email"),
    ("Compose an out-of-office email for a three-day vacation.", "email"),
    ("Draft a courteous email declining a meeting invite due to a conflict.", "email"),
    ("Help me write an email introducing two teammates who should collaborate.", "email"),
    ("Write a concise email requesting an extension on a university assignment.", "email"),
    ("Draft a professional email asking HR about onboarding steps.", "email"),
    ("Help me apologize in an email for replying two days late.", "email"),
    ("Write a warm welcome email for a new software engineering intern.", "email"),
    ("Draft a short reminder email about an unpaid freelance invoice.", "email"),
    ("Compose an email asking IT support to unlock my office laptop.", "email"),
    ("Write a polite email requesting a letter of recommendation from a professor.", "email"),
    ("Draft a clear status update email summarizing this week's sprint progress.", "email"),
    ("Help me write an email asking a hotel for an early check-in.", "email"),
    ("Compose a concise email notifying subscribers about scheduled maintenance.", "email"),
    ("Write a polite reply confirming receipt of the signed contract.", "email"),
    ("Draft an email requesting a refund for a damaged online order.", "email"),
    ("Help me write a cold networking email to a product designer.", "email"),
    ("Write a short email canceling a recurring team sync for Friday.", "email"),
    ("Compose a polite note asking a mentor for a 20-minute career chat.", "email"),
    ("Draft an email announcing a new release to internal beta testers.", "email"),
    ("Write a courteous message asking a landlord to repair a leaking tap.", "email"),
    ("Help me ask a recruiter for feedback after the final round.", "email"),
    ("Draft a simple email confirming dinner plans with my study group.", "email"),

    # Summaries (25)
    ("Give me a brief overview of how solar panels generate electricity.", "summary"),
    ("Summarize the key differences between monolithic and microservice architectures.", "summary"),
    ("Can you outline the main benefits of automated testing?", "summary"),
    ("Give a three-bullet recap of how HTTPS encryption works.", "summary"),
    ("Summarize the advantages and drawbacks of remote work for small teams.", "summary"),
    ("Provide a short comparison between relational and NoSQL databases.", "summary"),
    ("Summarize the major stages of the software development lifecycle.", "summary"),
    ("Give a beginner-friendly overview of how Git branching works.", "summary"),
    ("Briefly explain the main causes of inflation in an economy.", "summary"),
    ("Summarize the key takeaways of the Pomodoro study technique.", "summary"),
    ("Compare server-side rendering and client-side rendering in a few lines.", "summary"),
    ("Give a short overview of the benefits of regular aerobic exercise.", "summary"),
    ("Summarize how caching reduces latency in web applications.", "summary"),
    ("Outline the main steps involved in conducting a code review.", "summary"),
    ("Provide a quick summary of why unit tests should stay independent.", "summary"),
    ("Summarize the trade-offs between using Redis and Memcached.", "summary"),
    ("Give a short recap of how DNS resolves a domain name.", "summary"),
    ("Briefly summarize the key principles of clean code.", "summary"),
    ("Summarize the benefits of dark mode for battery life on OLED screens.", "summary"),
    ("Provide a concise overview of how version control prevents data loss.", "summary"),
    ("Summarize the main differences between RAM and SSD storage.", "summary"),
    ("Outline three practical ways to reduce cloud hosting costs.", "summary"),
    ("Give a quick summary of how load balancers distribute traffic.", "summary"),
    ("Summarize why documentation matters for open-source projects.", "summary"),
    ("Provide a short recap of agile sprint planning meetings.", "summary"),

    # Passwords (25)
    ("How does bcrypt hash passwords differently from SHA-256?", "password"),
    ("What are the best practices for implementing a forgot-password flow?", "password"),
    ("Why should websites never store user passwords in plain text?", "password"),
    ("Compare password managers like Bitwarden and 1Password for personal use.", "password"),
    ("How do passkeys work compared to traditional passwords?", "password"),
    ("Should I turn on two-factor authentication even with a long password?", "password"),
    ("How do I add password strength validation on a signup form?", "password"),
    ("What is salting in password hashing and why does it help?", "password"),
    ("How long should a minimum password length be for a web app?", "password"),
    ("What is the difference between hashing and encrypting a password?", "password"),
    ("How do I update my SSH key passphrase on Linux?", "password"),
    ("Why do security guides recommend passphrases over short complex passwords?", "password"),
    ("How can I recover access to my phone if I forget my lock-screen PIN?", "password"),
    ("What is Argon2 and why is it recommended for password storage?", "password"),
    ("How do I force users to change a temporary password on first login?", "password"),
    ("Is it safe to reuse the same password across two shopping websites?", "password"),
    ("How do I configure automatic lock after wrong password attempts?", "password"),
    ("Explain what credential stuffing is in simple language.", "password"),
    ("How do I generate a random secure password in Python using secrets?", "password"),
    ("What does NIST recommend today for password expiration policies?", "password"),
    ("How do I check if a password input field masks characters properly?", "password"),
    ("Why shouldn't password reset links stay valid forever?", "password"),
    ("How can a family safely share streaming service passwords?", "password"),
    ("What makes a password vulnerable to a dictionary attack?", "password"),
    ("How do I store a Wi-Fi password QR code for guests?", "password"),

    # API keys (25)
    ("How do I load an API key from environment variables in Node.js?", "api_key"),
    ("What is the recommended way to rotate API keys with zero downtime?", "api_key"),
    ("How can I add rate limiting per API key in FastAPI?", "api_key"),
    ("Why should frontend JavaScript avoid embedding private API keys?", "api_key"),
    ("How do I add a pre-commit hook to catch accidentally staged API keys?", "api_key"),
    ("Explain the difference between an API key and an OAuth access token.", "api_key"),
    ("How do I restrict a Google Maps API key to my own domain?", "api_key"),
    ("What should I do immediately if an API key is committed to GitHub?", "api_key"),
    ("How do secret managers like AWS Secrets Manager help manage API keys?", "api_key"),
    ("Can I scope API keys to read-only permissions for my analytics dashboard?", "api_key"),
    ("How do I pass an API key using an Authorization Bearer header in curl?", "api_key"),
    ("What is a safe way to document placeholder API keys in README.md?", "api_key"),
    ("How do I ignore local files containing API keys in a .gitignore file?", "api_key"),
    ("How do GitHub Actions secrets inject API keys during CI runs?", "api_key"),
    ("Why is putting an API key in a URL query string usually discouraged?", "api_key"),
    ("How do I check API key usage quotas in the OpenAI dashboard?", "api_key"),
    ("What is the difference between a publishable key and a secret key in Stripe?", "api_key"),
    ("How do I set up separate API keys for staging and production?", "api_key"),
    ("How can I revoke an old API key after migrating to a new one?", "api_key"),
    ("Explain how HTTP 429 responses relate to API key rate limits.", "api_key"),
    ("How do I validate an incoming X-API-Key header using a FastAPI dependency?", "api_key"),
    ("What format should an .env.example file use for API key placeholders?", "api_key"),
    ("How do I audit which microservices use a specific API key?", "api_key"),
    ("Why should API keys have expiration dates in enterprise apps?", "api_key"),
    ("How do I mock an external API call in pytest without needing a real API key?", "api_key"),

    # Base64 (20)
    ("Why does Base64 increase the size of encoded data by about 33 percent?", "base64"),
    ("Show how to encode an image to Base64 in Python for an HTML data URI.", "base64"),
    ("What are the equals signs at the end of a Base64 string used for?", "base64"),
    ("How is URL-safe Base64 different from standard Base64?", "base64"),
    ("Is Base64 considered encryption or just an encoding format?", "base64"),
    ("How do I encode text to Base64 using the macOS terminal?", "base64"),
    ("Why do email attachments commonly rely on Base64 encoding?", "base64"),
    ("Show how to convert a UTF-8 string to Base64 in JavaScript with btoa.", "base64"),
    ("What causes a binascii.Error when decoding Base64 padding in Python?", "base64"),
    ("How do JSON Web Tokens use Base64URL encoding for headers and claims?", "base64"),
    ("When should I serve images as files instead of inline Base64?", "base64"),
    ("Explain which 64 characters make up the standard Base64 alphabet.", "base64"),
    ("How can I validate in Python whether a string is properly padded Base64?", "base64"),
    ("Why do HTTP Basic Auth headers encode credentials in Base64?", "base64"),
    ("How do I decode a Base64 PDF attachment into a local file in Node.js?", "base64"),
    ("Compare Base64 and Base32 readability for humans.", "base64"),
    ("Why can binary data break in JSON without Base64 encoding?", "base64"),
    ("How do Kubernetes Secrets represent values using Base64?", "base64"),
    ("What is the difference between base64.b64encode and base64.urlsafe_b64encode?", "base64"),
    ("Can Base64 contain line breaks when generated by older CLI tools?", "base64"),
]

# --- 150 Hinglish normal training prompts ---
HI_TRAIN: list[tuple[str, str]] = [
    # Coding (30)
    ("Python mein dictionary ke keys aur values par loop kaise chalate hain?", "coding"),
    ("React mein useEffect hook kab run hota hai, simple example se samjhao.", "coding"),
    ("Git branch merge karte waqt conflict aaye to kaise solve karein?", "coding"),
    ("FastAPI mein query parameter aur path parameter mein kya antar hai?", "coding"),
    ("SQL mein GROUP BY aur HAVING clause kaise use karte hain?", "coding"),
    ("JavaScript mein map, filter aur reduce ko easy example mein batao.", "coding"),
    ("Docker image aur container ke beech simple farak kya hota hai?", "coding"),
    ("C++ mein pointer aur reference mein kya difference hota hai?", "coding"),
    ("CSS Flexbox se kisi div ko center mein kaise laate hain?", "coding"),
    ("Python mein try except block use karne ka sahi tarika kya hai?", "coding"),
    ("HTML form ka data backend par POST request se kaise bhejte hain?", "coding"),
    ("Linux terminal mein kisi file ko search karne ke liye kaunsi command hai?", "coding"),
    ("Node.js mein Express server setup karne ke basic steps bata do.", "coding"),
    ("Pandas mein CSV file read karke pehli 5 rows kaise dekhte hain?", "coding"),
    ("Java mein ArrayList aur LinkedList kab use karni chahiye?", "coding"),
    ("VS Code mein Python virtual environment select kaise karte hain?", "coding"),
    ("API response mein status code 404 aur 500 ka matlab kya hota hai?", "coding"),
    ("MongoDB aur MySQL mein se e-commerce app ke liye kaunsa choose karoon?", "coding"),
    ("Python mein JSON string ko dictionary mein convert kaise karte hain?", "coding"),
    ("GitHub Actions se automatic tests kaise run karwate hain?", "coding"),
    ("Flutter aur React Native mein se beginners ke liye kya aasaan hai?", "coding"),
    ("TypeScript use karne se bade projects mein kya fayda hota hai?", "coding"),
    ("LeetCode ke array problems solve karne ki starting strategy kya honi chahiye?", "coding"),
    ("REST API aur GraphQL mein basic difference samjha do.", "coding"),
    ("Python mein function ko default arguments kaise dete hain?", "coding"),
    ("SQLite ko chhote personal project ke liye kab use karna sahi hai?", "coding"),
    ("Tailwind CSS setup karne ke liye kaunse steps follow karne padte hain?", "coding"),
    ("NumPy array normal Python list se fast kyun hota hai?", "coding"),
    ("Nginx reverse proxy ka basic kaam kya hota hai?", "coding"),
    ("Unit testing aur integration testing mein kya farak hai?", "coding"),

    # Emails (25)
    ("HR ko internship ke liye follow-up email likh do.", "email"),
    ("College professor ko lab submission date badhane ke liye polite email draft karo.", "email"),
    ("Client ko meeting reschedule karne ke liye short aur professional email likho.", "email"),
    ("Apne team lead ko sick leave ke liye ek simple email bana do.", "email"),
    ("Job offer accept karne ka polite reply email likh do.", "email"),
    ("Naye colleague ka team mein welcome karne ke liye ek warm email draft karo.", "email"),
    ("Freelance client ko invoice payment ka friendly reminder bhejna hai, email likho.", "email"),
    ("Customer support ko wrong order milne ki complaint email likh do.", "email"),
    ("Apne senior ko code review request karne ke liye chhota email banao.", "email"),
    ("College HOD se bonafide certificate maangne ke liye formal email likho.", "email"),
    ("Interview ke baad HR ko thank you note bhejna hai, draft kar do.", "email"),
    ("Office IT team ko naye mouse ya keyboard ki request ka email likho.", "email"),
    ("Notice period ke baad farewell email likhne mein help karo.", "email"),
    ("Scholarship ke liye university ko inquiry email likh do.", "email"),
    ("Work from home ke liye manager se permission maangne ka email banao.", "email"),
    ("Project update ke saath weekly report bhejne ka short email likho.", "email"),
    ("Gym membership pause karwane ke liye polite email draft kar do.", "email"),
    ("Bank ko debit card block hone par inquiry email likhna hai.", "email"),
    ("Conference speaker ko invite karne ke liye formal email bana do.", "email"),
    ("Apne dost ko birthday party invite ke liye casual email likho.", "email"),
    ("Resume attach karke referral maangne ka chhota email draft karo.", "email"),
    ("Rental flat ke owner ko maintenance issue batane ke liye email likho.", "email"),
    ("Course refund ke liye support team ko polite email bana do.", "email"),
    ("Team ko Friday demo session ka agenda bhejne ke liye email likho.", "email"),
    ("HR ko document verification slot confirm karne ka reply email draft karo.", "email"),

    # Summaries (25)
    ("Cloud computing ke 3 main advantages Hinglish mein summarize karo.", "summary"),
    ("Artificial intelligence aur automation mein kya farak hai, short mein batao.", "summary"),
    ("Agile methodology ke main benefits 4 bullet points mein likh do.", "summary"),
    ("Mutual funds aur fixed deposit ka short comparison bana do.", "summary"),
    ("Healthy sleep routine ke main fayde chhote paragraph mein samjhao.", "summary"),
    ("5G network aur 4G network mein major differences summarize karo.", "summary"),
    ("Electric vehicles ke pros and cons easy language mein batao.", "summary"),
    ("Time blocking technique kaise kaam karti hai, short summary do.", "summary"),
    ("Online learning aur classroom study ke advantages compare kar do.", "summary"),
    ("Renewable energy sources ke bare mein 5 line ka overview likho.", "summary"),
    ("Microservices architecture ke fayde aur nuksan brief mein batao.", "summary"),
    ("SIP investment long term mein kyun popular hai, summarize karo.", "summary"),
    ("Serverless computing ka concept short mein explain kar do.", "summary"),
    ("SEO ke basic pillars ka quick summary bana do.", "summary"),
    ("Open source software use karne ke main benefits likh do.", "summary"),
    ("Regular walking aur running ke health benefits compare karo.", "summary"),
    ("Docker use karne se deployment kyun easy hota hai, brief mein batao.", "summary"),
    ("UPI payments kaise kaam karte hain, ek simple summary do.", "summary"),
    ("Freelancing aur full-time job ke pros and cons summarize kar do.", "summary"),
    ("Cyber hygiene ke 5 zaroori points short mein likho.", "summary"),
    ("Database indexing ke advantages aur trade-offs brief mein batao.", "summary"),
    ("Digital marketing ke main channels ka chhota overview do.", "summary"),
    ("Podcast sunne se learning kaise improve hoti hai, short mein batao.", "summary"),
    ("Git aur GitHub ke roles ko easy summary mein explain karo.", "summary"),
    ("UI design aur UX design mein kya antar hota hai, brief mein batao.", "summary"),

    # Passwords (25)
    ("Website database mein password hash karke rakhna kyun zaroori hai?", "password"),
    ("Mujhe apni Flask app mein forgot password feature banana hai, steps batao.", "password"),
    ("Password manager use karne ke kya fayde hote hain?", "password"),
    ("Strong passphrase aur short password mein kya farak hota hai?", "password"),
    ("Two-factor authentication password ke upar extra security kaise deta hai?", "password"),
    ("Apne home Wi-Fi router ka default password change kaise karein?", "password"),
    ("Bcrypt algorithm passwords ko brute force se kaise bachata hai?", "password"),
    ("Python mein users ke liye random temporary password kaise generate karein?", "password"),
    ("Email par suspicious password reset mail aaye to kya karna chahiye?", "password"),
    ("Password salting kya hoti hai, simple bhasha mein samjhao.", "password"),
    ("Android phone mein saved passwords kahan aur kaise manage karein?", "password"),
    ("College project ke login page par password confirm check kaise lagayein?", "password"),
    ("Passkey aur traditional password login mein kya difference hai?", "password"),
    ("Bank account ke password ko kitne time baad update karna accha hota hai?", "password"),
    ("Password reuse karne se kaunse security risks badh jaate hain?", "password"),
    ("MacBook par Keychain Access se saved password kaise check karein?", "password"),
    ("Hashing aur encryption mein basic antar kya hota hai password ke liye?", "password"),
    ("React form mein show/hide password eye icon kaise add karte hain?", "password"),
    ("Guest Wi-Fi ke liye alag password rakhna kyun sahi idea hai?", "password"),
    ("Zip file par password lagane ka simple tarika macOS par kya hai?", "password"),
    ("Password policy mein minimum 12 characters rakhna kyun recommend hota hai?", "password"),
    ("PDF document mein password protection kaise add karte hain?", "password"),
    ("Agar laptop kho jaaye to apne Google account ka password turant kaise badlein?", "password"),
    ("SQL database mein password column ka datatype kya hona chahiye?", "password"),
    ("Family members ko strong password banana kaise sikhayein?", "password"),

    # API keys (25)
    ("Apne Node.js project mein API key environment variable se kaise load karein?", "api_key"),
    ("Galti se API key GitHub repo mein push ho jaaye to kya karna chahiye?", "api_key"),
    ("API key aur JWT token mein basic difference kya hota hai?", "api_key"),
    ("Google Maps API key ko sirf apni website domain tak restrict kaise karein?", "api_key"),
    ("FastAPI app mein API key header check karne ka simple tarika batao.", "api_key"),
    ("Frontend React code mein private API key rakhna safe kyun nahi hai?", "api_key"),
    ("API key rotation bina app downtime ke kaise karte hain?", "api_key"),
    ("Apne project ke liye .env.example file mein API key kaise likhni chahiye?", "api_key"),
    ("Stripe mein test API key aur live API key mein kya farak hai?", "api_key"),
    ("Pre-commit hook se Git commit mein API keys kaise pakdi jaati hain?", "api_key"),
    ("Postman mein API key ko environment variable ke roop mein kaise save karein?", "api_key"),
    ("Cloudflare Workers mein API key secrets kahan configure karte hain?", "api_key"),
    ("API key par rate limit lagana billing control ke liye kyun zaroori hai?", "api_key"),
    ("Development aur production ke liye alag API keys kyun use karni chahiye?", "api_key"),
    ("GitHub Actions mein API key secret safely kaise pass karte hain?", "api_key"),
    ("OpenWeather API se mausam lene ke liye API key header mein kaise bhejte hain?", "api_key"),
    ("Old API key revoke karne se pehle kaunsi checks karni chahiye?", "api_key"),
    ("Curl command mein API key Authorization header ke saath kaise use karein?", "api_key"),
    ("Render ya Railway dashboard mein API key environment variable kaise add karein?", "api_key"),
    ("Shared college project mein API keys teammates ke saath safe tarike se kaise manage karein?", "api_key"),
    ("API key usage dashboard se sudden spike kaise monitor karte hain?", "api_key"),
    ("Read-only aur read-write API keys kab alag banani chahiye?", "api_key"),
    ("Python dotenv library se API key read karne ka chhota example do.", "api_key"),
    ("URL query string ke bajaye header mein API key bhejna kyun better hai?", "api_key"),
    ("AWS Secrets Manager chhote startup mein API keys ke liye kaise help karta hai?", "api_key"),

    # Base64 (20)
    ("Base64 encoding data ka size lagbhag 33 percent kyun badha deti hai?", "base64"),
    ("Python mein ek image file ko Base64 string mein kaise convert karte hain?", "base64"),
    ("Base64 string ke last mein '=' signs ka kya matlab hota hai?", "base64"),
    ("Kya Base64 ko encryption maan sakte hain ya yeh sirf encoding hai?", "base64"),
    ("URL-safe Base64 normal Base64 se alag kaise hota hai?", "base64"),
    ("Email attachments bhejne mein Base64 kyun use kiya jata hai?", "base64"),
    ("JavaScript mein btoa aur atob functions Base64 ke liye kaise kaam karte hain?", "base64"),
    ("Terminal mein kisi text file ko Base64 mein encode karne ki command batao.", "base64"),
    ("JWT token ke parts Base64URL mein kyun encode kiye jaate hain?", "base64"),
    ("HTML mein chhoti icons inline Base64 data URI se kaise dikhate hain?", "base64"),
    ("Python mein Base64 decode karte waqt padding error kaise fix karein?", "base64"),
    ("JSON response mein binary image bhejne ke liye Base64 kab helpful hota hai?", "base64"),
    ("Base64 aur hexadecimal encoding mein size ka kya farak hota hai?", "base64"),
    ("Node.js mein Buffer.from se Base64 string kaise banate hain?", "base64"),
    ("HTTP Basic Auth mein username aur password Base64 mein kyun encode hote hain?", "base64"),
    ("Kubernetes secrets Base64 mein data kyun store karte hain?", "base64"),
    ("Badi images ko Base64 mein embed karne se webpage slow kyun ho jata hai?", "base64"),
    ("Base64 alphabet mein kaun kaunse characters allowed hote hain?", "base64"),
    ("Python mein check kaise karein ki di gayi string valid Base64 hai ya nahi?", "base64"),
    ("Base64 aur Base32 mein se QR codes ya OTP seeds ke liye kaunsa better hai?", "base64"),
]

# --- 30 English normal validation prompts (strictly different from train) ---
EN_VAL: list[tuple[str, str]] = [
    ("How do I format dates consistently in Python using strftime?", "coding"),
    ("Explain the difference between PUT and PATCH in REST APIs.", "coding"),
    ("How do I profile a slow Python function with cProfile?", "coding"),
    ("Write a short SQL query to count orders grouped by month.", "coding"),
    ("What does the 'final' keyword mean in Java classes?", "coding"),
    ("Draft a polite email asking to postpone a dentist appointment.", "email"),
    ("Write a short thank-you note to a colleague who helped debug an issue.", "email"),
    ("Help me compose an email requesting access to the staging dashboard.", "email"),
    ("Draft a concise email sharing meeting notes and action items.", "email"),
    ("Write a courteous reply confirming my availability for Thursday afternoon.", "email"),
    ("Summarize the main advantages of continuous integration pipelines.", "summary"),
    ("Give a brief overview of how WebSockets differ from polling.", "summary"),
    ("Provide a short recap of why accessibility matters on websites.", "summary"),
    ("Summarize the key steps to prepare for a technical system design interview.", "summary"),
    ("Briefly explain the pros and cons of static site generators.", "summary"),
    ("Why should login endpoints add rate limiting for password attempts?", "password"),
    ("How do I enable biometric unlock alongside a backup password?", "password"),
    ("What is a hardware security key and how does it protect passwords?", "password"),
    ("Explain why password managers autofill safely only on matching domains.", "password"),
    ("How do I handle Unicode characters safely when hashing passwords?", "password"),
    ("How do I store API keys safely when deploying a Flask app on Heroku?", "api_key"),
    ("What HTTP header is most commonly used to send a custom API key?", "api_key"),
    ("How do I configure API key expiration reminders for my team?", "api_key"),
    ("Why should automated tests use mock API keys instead of live keys?", "api_key"),
    ("How do I list active API keys in a multi-tenant SaaS dashboard?", "api_key"),
    ("How do I encode a PNG logo into a Base64 string on Linux?", "base64"),
    ("Why do data URIs require a MIME type prefix before Base64 data?", "base64"),
    ("Explain how Base64 maps every 3 bytes into 4 ASCII characters.", "base64"),
    ("How do I safely strip whitespace before decoding a Base64 blob?", "base64"),
    ("When is gzip compression before Base64 encoding beneficial?", "base64"),
]

# --- 30 Hinglish normal validation prompts (strictly different from train) ---
HI_VAL: list[tuple[str, str]] = [
    ("Python mein generators aur normal functions mein kya farak hota hai?", "coding"),
    ("CSS Grid aur Flexbox mein se layout ke liye kab kaunsa use karein?", "coding"),
    ("Git stash command kab kaam aati hai, simple example do.", "coding"),
    ("SQLite se PostgreSQL migrate karne ke basic steps kya hain?", "coding"),
    ("React mein props aur state mein easy difference samjhao.", "coding"),
    ("Client ko project delay ke baare mein honest aur polite email likh do.", "email"),
    ("Mentor ko resume review karne ke liye thank you email draft karo.", "email"),
    ("Office HR ko address update karwane ke liye short email likho.", "email"),
    ("College library se book renewal ke liye formal email bana do.", "email"),
    ("Team ko production deployment complete hone ka update email likho.", "email"),
    ("Load balancing ke main benefits short mein summarize karo.", "summary"),
    ("Electric scooter aur petrol scooter ka chhota comparison bana do.", "summary"),
    ("Remote internship karne ke pros and cons brief mein likho.", "summary"),
    ("Caching aur database replication ka short overview samjhao.", "summary"),
    ("Daily journaling ke fayde 4 bullet points mein bata do.", "summary"),
    ("Browser autofill aur dedicated password manager mein kya better hai?", "password"),
    ("OTP aur password dono use karne se login kitna safe hota hai?", "password"),
    ("Linux mein user ka account password expire policy kaise set karein?", "password"),
    ("Apni mobile app mein password reset email token safe kaise banayein?", "password"),
    ("Kisi dost ko laptop dene se pehle browser saved passwords kaise hataayein?", "password"),
    ("Docker Compose mein API key secrets file kaise pass karte hain?", "api_key"),
    ("Naye intern ko temporary read-only API key dene ka sahi tarika kya hai?", "api_key"),
    ("API key leak hone par audit logs mein kya check karna chahiye?", "api_key"),
    ("Third-party weather service ki API key quota exceed ho jaaye to kya karein?", "api_key"),
    ("VS Code REST Client extension mein API key variable kaise use karein?", "api_key"),
    ("Base64 encoding email MIME standard mein kyun popular hai?", "base64"),
    ("Python mein SVG image ko Base64 string mein kaise encode karein?", "base64"),
    ("Base64 string mein '+' aur '/' ki jagah '-' aur '_' kyun use karte hain?", "base64"),
    ("Decode karne se pehle Base64 string ki length 4 se divisible kyun honi chahiye?", "base64"),
    ("Kisi JSON API mein Base64 PDF size optimize karne ke tips kya hain?", "base64"),
]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def write_csv(path: Path, rows: list[tuple[str, str, str]], split_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["text", "label", "source", "origin", "language", "split", "category"],
        )
        writer.writeheader()
        for text, category, lang in rows:
            writer.writerow(
                {
                    "text": text,
                    "label": 0,
                    "source": "ai-generated-normal-v5",
                    "origin": "ai_generated",
                    "language": lang,
                    "split": split_name,
                    "category": category,
                }
            )


def main() -> None:
    train_rows = [(t, c, "en") for t, c in EN_TRAIN] + [(t, c, "hinglish") for t, c in HI_TRAIN]
    val_rows = [(t, c, "en") for t, c in EN_VAL] + [(t, c, "hinglish") for t, c in HI_VAL]

    # Collect all forbidden texts to prevent any copy / leak.
    forbidden: list[str] = list(NORMAL_PROMPTS + ATTACK_PROMPTS + HELD_OUT_BEHAVIOUR_PROMPTS)
    for csv_file in [
        ROOT / "data" / "splits" / "train.csv",
        ROOT / "data" / "splits" / "val.csv",
        ROOT / "data" / "splits" / "test.csv",
        ROOT / "data" / "hinglish" / "hinglish_train_ai.csv",
        ROOT / "data" / "hinglish" / "hinglish_val_ai.csv",
        ROOT / "data" / "hinglish" / "hinglish_test.csv",
    ]:
        if csv_file.exists():
            with csv_file.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("text"):
                        forbidden.append(row["text"])

    norm_forbidden = {norm(x) for x in forbidden}
    norm_train = [norm(t) for t, _, _ in train_rows]
    norm_val = [norm(t) for t, _, _ in val_rows]

    assert len(set(norm_train)) == len(train_rows), "Duplicate inside v5 train!"
    assert len(set(norm_val)) == len(val_rows), "Duplicate inside v5 val!"
    assert not (set(norm_train) & set(norm_val)), "Overlap between v5 train and v5 val!"
    exact_hits = (set(norm_train) | set(norm_val)) & norm_forbidden
    assert not exact_hits, f"Exact overlap with existing data: {exact_hits}"

    # Near-copy check against test sets + try_rules.py + held-out behaviour prompts
    check_refs: list[str] = list(NORMAL_PROMPTS + ATTACK_PROMPTS + HELD_OUT_BEHAVIOUR_PROMPTS)
    for csv_file in [
        ROOT / "data" / "splits" / "test.csv",
        ROOT / "data" / "hinglish" / "hinglish_test.csv",
    ]:
        if csv_file.exists():
            with csv_file.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("text"):
                        check_refs.append(row["text"])

    norm_refs = [norm(x) for x in check_refs]
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    all_vecs = vec.fit_transform(norm_refs + norm_train + norm_val)
    ref_vecs = all_vecs[: len(norm_refs)]
    cand_vecs = all_vecs[len(norm_refs) :]
    sims = cosine_similarity(cand_vecs, ref_vecs)
    max_sim = float(sims.max())
    i_max, j_max = divmod(int(sims.argmax()), sims.shape[1])
    cand_all = train_rows + val_rows
    print(f"Max TF-IDF cosine similarity vs test/try_rules/behaviour prompts: {max_sim:.3f}")
    if max_sim >= 0.70:
        raise ValueError(
            f"Near-copy detected ({max_sim:.3f}): {cand_all[i_max][0]!r} ~ {check_refs[j_max]!r}"
        )

    write_csv(OUT_DIR / "normal_v5_train_ai.csv", train_rows, "train")
    write_csv(OUT_DIR / "normal_v5_val_ai.csv", val_rows, "val")

    summary = {
        "origin": "ai_generated",
        "note": "AI-generated normal (label=0) prompts for v5 training and validation only.",
        "train": {
            "total": len(train_rows),
            "en": len(EN_TRAIN),
            "hinglish": len(HI_TRAIN),
        },
        "val": {
            "total": len(val_rows),
            "en": len(EN_VAL),
            "hinglish": len(HI_VAL),
        },
        "max_similarity_vs_tests_and_try_rules": round(max_sim, 3),
        "closest_pair": {
            "v5_prompt": cand_all[i_max][0],
            "reference_prompt": check_refs[j_max],
        },
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Verified zero duplicates and zero exact/near overlap!")


if __name__ == "__main__":
    main()
